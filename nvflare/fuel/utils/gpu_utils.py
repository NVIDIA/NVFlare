# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
import json
import logging
import os
import subprocess
from typing import List, Optional

CUDA_VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"
_MIB = 1024 * 1024
_NVIDIA_SMI_TIMEOUT_SECONDS = 30.0

logger = logging.getLogger(__name__)


def has_nvidia_smi() -> bool:
    from shutil import which

    return which("nvidia-smi") is not None


def has_rocm_smi() -> bool:
    from shutil import which

    return which("rocm-smi") is not None


def has_amd_smi() -> bool:
    from shutil import which

    return which("amd-smi") is not None


def use_nvidia_smi(query: str, report_format: str = "csv", *, timeout: float = _NVIDIA_SMI_TIMEOUT_SECONDS):
    """Run a query with a command timeout and return its output lines.

    Return None if nvidia-smi is missing; raise RuntimeError for command failures.
    """
    if has_nvidia_smi():
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}", f"--format={report_format}"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError) as e:
            raise RuntimeError(f"Failed to call nvidia-smi with query {query}") from e
        rc = result.returncode
        if rc != 0:
            raise RuntimeError(f"Failed to call nvidia-smi with query {query}", result.stderr)
        else:
            return result.stdout.splitlines()
    return None


def use_rocm_smi(args: List[str], *, timeout: Optional[float] = None):
    """Runs rocm-smi with the given arguments and returns stdout lines.

    Returns None if rocm-smi is not present. Raises on a non-zero return code
    (including a negative one from a signal-killed process, so a stalled or
    killed command surfaces as a failure instead of an empty inventory) so the
    caller can surface the failure the same way the nvidia-smi path does.
    """
    if has_rocm_smi():
        result = subprocess.run(
            ["rocm-smi", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rc = result.returncode
        if rc != 0:
            raise Exception(f"Failed to call rocm-smi with args {args}", result.stderr)
        return result.stdout.splitlines()
    return None


def use_amd_smi(args: List[str], *, timeout: Optional[float] = None):
    """Runs amd-smi with the given arguments and returns the parsed JSON output.

    Returns None if amd-smi is not present. Confirmed in the actual Jenkins tester
    image: amd-smi exits with rc==255 and no usable stdout when no GPU/driver is
    visible to the process (e.g. no /dev/kfd or /dev/dri passthrough) -- that is
    "no GPU here", not a tool failure, so it yields an empty result rather than
    raising. Any other non-zero return code (including a negative one from a
    signal-killed process) is a genuine failure and still raises, the same way
    the nvidia-smi/rocm-smi wrappers do.
    """
    if not has_amd_smi():
        return None
    result = subprocess.run(
        ["amd-smi", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    rc = result.returncode
    if rc == 255:
        return []
    if rc != 0:
        raise Exception(f"Failed to call amd-smi with args {args}", result.stderr)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise Exception(f"Failed to parse amd-smi JSON output for args {args}", result.stdout) from e


def _parse_gpu_mem(result: str = None, unit: str = "MiB") -> List:
    gpu_memory = []
    if result:
        for i in result[1:]:
            mem, mem_unit = i.split(" ")
            if mem_unit != unit:
                raise RuntimeError("Memory unit does not match.")
            gpu_memory.append(int(mem))
    return gpu_memory


def _rocm_csv_rows(lines: List[str]):
    """Yields (header, data-rows) from rocm-smi --csv output.

    rocm-smi emits a header row followed by one row per card (``card0``,
    ``card1``, ...). Blank/summary trailer lines are ignored. Returns
    ``(header_cols, [row_cols, ...])`` or ``(None, [])`` when there is no data.
    """
    if not lines:
        return None, []
    rows = [ln.strip() for ln in lines if ln.strip()]
    if len(rows) < 2:
        return None, []
    header = [c.strip() for c in rows[0].split(",")]
    data = []
    for ln in rows[1:]:
        cols = [c.strip() for c in ln.split(",")]
        # Only real card rows (the device column starts with "card").
        if cols and cols[0].lower().startswith("card"):
            data.append(cols)
    return header, data


def _rocm_mem_col(header: List[str], kw: str, required: bool = True) -> Optional[int]:
    """Finds the index of the VRAM ``total`` or ``used`` column, header-driven.

    Tolerates rocm-smi column-name/order drift across ROCm versions. The "total"
    column MUST be exclusive of the Used column: "VRAM Total Used Memory (B)"
    contains BOTH "total" and "used", so matching "total" alone would collide
    with the Used column if rocm-smi ever emits Used before Total. So for the
    total column we require "total" present AND "used" absent; the used column
    (only the Used column contains "used") needs no exclusion.

    With ``required=False`` a missing column yields None instead of raising, for
    callers that can proceed without it.
    """
    exclude = "used" if kw == "total" else None
    for idx, name in enumerate(header):
        low = name.lower()
        if "vram" in low and kw in low and (exclude is None or exclude not in low):
            return idx
    if not required:
        return None
    raise RuntimeError(f"rocm-smi VRAM '{kw}' column not found in header: {header}")


def _rocm_gpu_ids(*, timeout: Optional[float] = None) -> List:
    """Enumerates AMD GPU indices via rocm-smi.

    Uses ``rocm-smi --showid --csv``; the device column is ``card<N>`` and N is
    the integer index. Falls back to ``--showmeminfo vram --csv`` (also one row
    per card) if --showid yields no card rows.
    """
    header, data = _rocm_csv_rows(use_rocm_smi(["--showid", "--csv"], timeout=timeout) or [])
    if not data:
        # Fallback: derive indices from the meminfo card rows.
        header, data = _rocm_csv_rows(use_rocm_smi(["--showmeminfo", "vram", "--csv"], timeout=timeout) or [])
    ids = []
    for cols in data:
        dev = cols[0].lower()
        # "card0" -> 0
        num = "".join(ch for ch in dev if ch.isdigit())
        if num != "":
            ids.append(int(num))
    return ids


def _rocm_gpu_mem(unit="MiB", which: str = "total", *, timeout: Optional[float] = _NVIDIA_SMI_TIMEOUT_SECONDS) -> List:
    """Enumerates per-card VRAM in the requested unit via rocm-smi.

    rocm-smi VRAM is reported in BYTES per card; we convert to MiB to match the
    nvidia-smi MiB contract. rocm-smi has no native free query, so
    ``free = total - used``.

    Not every device reports the Used column. On MI300A (APU, unified memory)
    the header is just ``device,VRAM Total Memory (B)``. Requiring that column
    unconditionally made ``get_host_gpu_memory_total()`` -- which does not need
    it -- raise on such hosts, which in turn stopped GPUResourceManager, and
    therefore the whole FL client, from starting. So the Used column is only
    looked up when free memory is actually requested, and when it is missing we
    report ``free == total`` rather than failing: rocm-smi is telling us it has
    no usage figure for this device, and an optimistic answer keeps the
    scheduler running where a hard error would take the client down.

    Defaults to the same finite timeout as the nvidia-smi path: rocm-smi's own
    default (``use_rocm_smi``'s ``timeout=None``) is unbounded, which would let
    a stalled rocm-smi call hang GPUResourceManager/GPUResourceConsumer forever.
    """
    if unit != "MiB":
        raise RuntimeError("rocm-smi enumeration only supports the MiB unit.")
    lines = use_rocm_smi(["--showmeminfo", "vram", "--csv"], timeout=timeout) or []
    header, data = _rocm_csv_rows(lines)
    if not data:
        return []
    total_idx = _rocm_mem_col(header, "total")
    used_idx = None
    if which != "total":
        used_idx = _rocm_mem_col(header, "used", required=False)
    mem = []
    for cols in data:
        total_b = int(cols[total_idx])
        used_b = 0 if used_idx is None else int(cols[used_idx])
        mem.append((total_b - used_b) // _MIB)
    return mem


def _amdsmi_gpu_ids(*, timeout: Optional[float] = None) -> List:
    """Enumerates AMD GPU indices via ``amd-smi list --json``.

    Each entry's ``gpu`` field is already the plain integer index -- unlike the
    rocm-smi path there is no ``cardN`` device-name prefix to strip.
    """
    data = use_amd_smi(["list", "--json"], timeout=timeout) or []
    return [int(entry["gpu"]) for entry in data]


def _amdsmi_gpu_mem(
    unit: str = "MiB", which: str = "total", *, timeout: Optional[float] = _NVIDIA_SMI_TIMEOUT_SECONDS
) -> List:
    """Enumerates per-card VRAM in the requested unit via ``amd-smi metric --json --mem-usage``.

    amd-smi reports ``free_vram`` natively, so unlike the rocm-smi path there is
    no total-minus-used arithmetic needed, and no unit conversion (captured live
    on this machine: values are already in MiB-equivalent units) beyond rejecting
    units amd-smi can't produce, matching the nvidia-smi/rocm-smi contract.

    Defaults to the same finite timeout as the nvidia-smi path: amd-smi's own
    default (``use_amd_smi``'s ``timeout=None``) is unbounded, which would let
    a stalled amd-smi call hang GPUResourceManager/GPUResourceConsumer forever.
    """
    if unit != "MiB":
        raise RuntimeError("amd-smi enumeration only supports the MiB unit.")
    key = "total_vram" if which == "total" else "free_vram"
    result = use_amd_smi(["metric", "--json", "--mem-usage"], timeout=timeout) or {}
    gpu_data = result.get("gpu_data", []) if isinstance(result, dict) else []
    return [int(entry["mem_usage"][key]["value"]) for entry in gpu_data]


def _no_gpu_tool_found() -> List:
    """Logs loudly when NO GPU-discovery tool is present at all.

    Distinct from a probe tool running cleanly and reporting 0 GPUs: this branch
    only runs when none of nvidia-smi/amd-smi/rocm-smi were found on PATH, which
    used to silently degrade to an empty GPU list indistinguishable from "this
    host genuinely has no GPU" -- making failures like a missing rocm-smi on a
    GPU-equipped CI image confusing instead of a clear, actionable error.
    """
    logger.error(
        "No GPU discovery tool found on PATH (checked nvidia-smi, amd-smi, rocm-smi); "
        "reporting 0 GPUs. If GPUs are expected on this host, install/expose one of "
        "these tools."
    )
    return []


def get_host_gpu_memory_total(unit="MiB") -> List:
    result = use_nvidia_smi("memory.total")
    if result is not None:
        return _parse_gpu_mem(result, unit)
    if has_rocm_smi():
        return _rocm_gpu_mem(unit, which="total")
    if has_amd_smi():
        return _amdsmi_gpu_mem(unit, which="total")
    return _no_gpu_tool_found()


def get_host_gpu_memory_free(unit="MiB") -> List:
    result = use_nvidia_smi("memory.free")
    if result is not None:
        return _parse_gpu_mem(result, unit)
    if has_rocm_smi():
        return _rocm_gpu_mem(unit, which="free")
    if has_amd_smi():
        return _amdsmi_gpu_mem(unit, which="free")
    return _no_gpu_tool_found()


def get_host_gpu_ids(*, timeout: float = _NVIDIA_SMI_TIMEOUT_SECONDS) -> List[int]:
    """Gets GPU IDs.

    Supports nvidia-smi (NVIDIA), rocm-smi (AMD, preferred -- a standalone
    CLI with no in-process Python bindings), and amd-smi (AMD, kept as a
    fallback). nvidia-smi is always preferred when present (behavior
    unchanged); rocm-smi is tried before amd-smi because amd-smi's ctypes
    bindings to libamd_smi.so can fail to resolve when invoked from a
    process that already has ROCm/HIP shared libraries loaded (e.g. via
    torch) -- rocm-smi has no such in-process library-loading path. When
    none of the three are present on PATH this is logged loudly and an
    empty list is returned (see ``_no_gpu_tool_found``).

    Raises RuntimeError if the nvidia-smi command fails or returns an
    invalid inventory.
    """
    result = use_nvidia_smi("index", timeout=timeout)
    if result is not None:
        if not result or len(result) < 2 or result[0].strip() != "index":
            raise RuntimeError("nvidia-smi did not return a GPU inventory")
        try:
            gpu_ids = [int(value.strip()) for value in result[1:]]
        except ValueError as e:
            raise RuntimeError("nvidia-smi returned invalid GPU indices") from e
        if any(gpu_id < 0 for gpu_id in gpu_ids) or len(gpu_ids) != len(set(gpu_ids)):
            raise RuntimeError("nvidia-smi returned invalid GPU indices")
        return gpu_ids
    if has_rocm_smi():
        return _rocm_gpu_ids(timeout=timeout)
    if has_amd_smi():
        return _amdsmi_gpu_ids(timeout=timeout)
    return _no_gpu_tool_found()


def get_visible_gpu_ids(host_gpu_ids: Optional[list[int]] = None) -> Optional[list[int]]:
    """Apply CUDA_VISIBLE_DEVICES to nvidia-smi GPU indices without querying the host.

    An unset mask returns host_gpu_ids, or None if no inventory was supplied.
    An empty mask returns []. Keep integer selectors in order without duplicates,
    stopping at a negative index, an empty item, or an index absent from a supplied inventory.
    A noninteger selector encountered before stopping returns None.
    """
    value = os.environ.get(CUDA_VISIBLE_DEVICES)
    if value is None:
        return list(host_gpu_ids) if host_gpu_ids is not None else None
    value = value.strip()
    if not value:
        return []

    gpu_ids = []
    seen = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            break
        try:
            gpu_id = int(item)
        except ValueError:
            return None
        if gpu_id < 0 or (host_gpu_ids is not None and gpu_id not in host_gpu_ids):
            break
        if gpu_id not in seen:
            gpu_ids.append(gpu_id)
            seen.add(gpu_id)
    return gpu_ids
