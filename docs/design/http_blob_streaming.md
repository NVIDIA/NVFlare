# Authenticated HTTP Blob Streaming for In-Memory Tensors

Status: proposed design (see NVIDIA/NVFlare#6123).

## Context & Problem

Profiling large PyTorch tensor transfers over NVFlare's F3 `DownloadService` shows that `safetensors` serialization takes only a small fraction of wall time, while the vast majority is spent in F3 `ByteStreamer` framing, `BufferList` reassembly, and `msgpack` wrapping.

Even after increasing chunk sizes and batching `safetensors` inside `DownloadService`, throughput remains well below raw `aiohttp` on the same host. *(Detailed measurements will accompany the implementation PR.)*

## Goals & Non-Goals

**Goals**
- Stream in-memory PyTorch tensors over NVFlare's existing `aiohttp` server and `ssl_context` with minimal memory overhead.
- Support optional parallel range GETs (`tensor_http_blob_parts`) to saturate high-latency or TLS links without extra full-payload copies.
- Preserve existing authorization semantics, replay protection, and automatic fallback to `DownloadService`.

**Non-Goals**
- Direct HTTP-to-disk streaming for models larger than RAM (kept as a follow-up; `_LazyRef`, `_TensorFileRef`, and `DiskTensorConsumer` fall back automatically to `DownloadService`).
- Replacing F3 `ByteStreamer` for control messages or general RPC traffic.

## Proposed Design

### 1. Control plane & authorization (`nvflare/fuel/f3/streaming/download_service.py`)
- New `download_service__blob_grant` RPC returns a short-lived 256-bit grant token, blob ID, `total_bytes`, and `parts` count.
- Gated by `permits_receiver(requester)` and requires an external HTTP listener / backbone connector (non-root/job cells connecting via `bb_int_connector` without owning an external HTTP listener fall back to `DownloadService`; URL discovery reuses the owning `AioHttpDriver` listener URL).
- Automatically falls back to `DownloadService` when `secure=True`: `download_tensors(..., secure=True)` forwards `MessageHeaderKey.SECURE` so `CoreCell.encrypt_payload()` encrypts reply payloads end to end to the target cell's certificate, whereas listener TLS alone does not preserve that guarantee across a TLS-terminating ingress (unless equivalent end-to-end payload encryption is added in a future revision). The server-side `download_service__blob_grant` handler must also reject/fall back when `request.get_header(MessageHeaderKey.SECURE, False)` is truthy so a buggy, version-skewed, or hostile peer cannot bypass end-to-end encryption.
- Atomic single-lock `begin_http_blob_slot()` (new) combines `CONFIRM_NONCE` validation with generation-slot tracking, releasing explicitly on supersede, `CANCEL`, budget failure, and `transaction_done`. The grant RPC registers the receiver in `_acquired_receivers`, mints/arms a pending-confirm nonce in `_pending_confirms` (or explicitly handles `CONFIRM_CAPABLE=False`), and brackets only each short RPC (grant issue, confirm, cancel) with `begin_op()` / `end_op()`—it must not hold `begin_op()` across the async HTTP download, which would stall `transaction_done()` for `OP_DRAIN_TIMEOUT` (60s). Only a still-active transfer accepts a matching `CONFIRM(SUCCESS)` or `CONFIRM(FAILED)`; supersede, `CANCEL`, budget failure, and `transaction_done()` clear the HTTP slot while preserving any final status and removing its pending nonce so late confirmations cannot reopen a finalized receiver.

### 2. HTTP data plane (`nvflare/fuel/f3/drivers/aio_http_driver.py`)
- Mounts `GET /f3/blob/{blob_id}` and `GET /f3/blob/{blob_id}/{part_idx}` on the existing `web.Application` and `ssl_context` (no extra port or listener).
- Authenticates requests via `X-NVF-Blob-Grant`, verified with SHA-256 and `hmac.compare_digest`.
- Security and resource bounds:
  - Single-use grant scoped per `(blob_id, part_idx)` so part 0 cannot be consumed ambiguously across both routes.
  - Bounded blob registry (`256` blobs, `16` parts max), per-blob `max_bytes`, and a guarded 5s purge loop.
  - Global total registry byte cap and per-receiver slot/byte bounds (configurable, exact defaults TBD), configurable short grant TTL, and per-part slow-reader idle/write timeout; when the registry or cap is full, the grant RPC rejects the request so the client falls back to `DownloadService`.
  - Client sets `allow_redirects=False` and `trust_env=False`, and validates `blob_id`, `total_bytes`, and `parts`.
  - Handler snapshots `segments`, `seg_ends`, and `keep_alive` before `await resp.prepare()` to avoid release races.
  - Callbacks run off-loop with exception isolation on an injected executor/callback hook (do not import `streaming.stream_utils` from `drivers/`). During HTTP progress, that hook also refreshes `DownloadService` liveness unconditionally—independent of the producer's optional `progress_cb` and without holding `begin_op()` open across the async HTTP download—so healthy long transfers do not trip `receiver_idle_timeout` or transaction inactivity timeout (`tx.timeout`) before `CONFIRM`. Inside the executor callback, the generation check, `requester not in ref.receiver_statuses`, `ref.mark_active()`, and `ref.mark_receiver_active(requester)` execute atomically under the same slot lock (no-op if cleared, stale, or finalized) so delayed callbacks from superseded, cancelled, or budget-failed transfers cannot resurrect liveness.
- Client streams via `iter_chunked(4 MiB)` directly into **disjoint slices of one preallocated `bytearray`**, so parallel `parts=N` adds minimal extra memory (only per-part chunk buffers).

### 3. Zero-copy serialization & loading (`nvflare/app_opt/pt/tensor_downloader.py`)
- Sender exposes the standard `safetensors` layout as zero-copy `memoryview` segments (cached once under `_prefetch_lock` for fan-out), handling CPU contiguous tensors only (calling `.contiguous()` as needed, and falling back to `DownloadService` for CUDA or unsupported tensors) before `.reshape(-1).view(torch.uint8)` for 0-dim tensor safety.
- Receiver deserializes with zero-copy `torch.frombuffer` after strict header, offset, and non-overlap validation:
  - 100 MiB header cap.
  - Writable `bytearray` fallback only for unaligned slices.
  - Zero PyTorch read-only tensor warnings.
- Supports `abort_signal`, `progress_cb`, and `DownloadCancelled` `CONFIRM(FAILED)`.

### 4. Configuration (`nvflare/fuel/f3/comm_config.py`)
- `tensor_http_blob_stream` (default: `True`): enable the fast path when eligible; otherwise fall back to `DownloadService`.
- `tensor_http_blob_parts` (default: `1`, clamped `[1, 16]`): number of parallel HTTP range GETs.

## Alternative Approaches

| Alternative | Why not chosen |
| --- | --- |
| Raise `max_chunk_size` and batch inside `DownloadService` | Still bottlenecked by `ByteStreamer` framing, `BufferList`, and `msgpack`. |
| Call `safetensors.torch.load(bytes(buf))` | Copies the full received payload instead of loading zero-copy via `torch.frombuffer`. |
| Make disk streaming the default path | Adds disk I/O overhead when models fit in RAM; automatic fallback to `DownloadService` covers larger-than-RAM models safely. |
| Separate HTTP server / port | Adds deployment, firewall, and TLS configuration complexity; reusing the existing `web.Application` and `ssl_context` avoids that. |

## Risks & Open Questions

- **Reverse-proxy / ingress behavior:** Deployments that only route WebSocket upgrades on the F3 port must allow `GET /f3/blob/*` with `X-NVF-Blob-Grant` or disable `tensor_http_blob_stream` (automatic fallback also protects unsupported listeners).
- **HTTP proxy bypass (`trust_env=False`):** Unlike the existing WebSocket client (`trust_env=True`), the blob client sets `trust_env=False`, so environments requiring HTTP proxy env vars will fail the HTTP fetch and fall back to `DownloadService`.
- **Default value of `tensor_http_blob_stream`:** Confirm with maintainers whether it should default to `True` immediately or roll out behind `False` for one release.
- **Buffer lifetime with `torch.frombuffer`:** Returned tensors alias the received `bytearray`; confirm callers holding a single small tensor or mutating weights in place are safe.
- **Mixed-version fallback:** Confirm older peers lacking `download_service__blob_grant` fall back cleanly to `DownloadService`.
- **Disk streaming follow-up:** Decide whether direct HTTP-to-disk streaming for `_LazyRef`, `_TensorFileRef`, and `DiskTensorConsumer` should be tracked as a separate issue.

## Planned Validation

The implementation PR will add a dedicated unit test suite covering:
- auth matrix, redirect refusal, registry/byte bounds, malformed headers, mixed dtypes / 0-dim / alignment, fallback gating (including `secure=True` falling back to `DownloadService` and server-side `download_service__blob_grant` rejecting truthy `MessageHeaderKey.SECURE`),
- concurrent grant retry races, `prepare()` release race, purge loop resilience, fan-out caching, and partial disconnects,
- abort/progress handling and atomic slot-locked `DownloadService` liveness refresh during HTTP progress with `progress_cb=None` (preventing `receiver_idle_timeout` / `tx.timeout` before `CONFIRM` without holding `begin_op()` open, and confirming stale/cancelled/superseded/budget-failed callbacks are no-ops),
- throughput and memory measurements.
