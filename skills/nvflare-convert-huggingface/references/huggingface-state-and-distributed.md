# Hugging Face State, PEFT, And Distributed Training

## Parameter Scope

Keep `params_scope="auto"` unless source evidence requires an override:

- a normal Trainer exchanges the full model state;
- a PEFT `PeftModel` exchanges adapter state only;
- `"adapter"` requires an actual PEFT model;
- `"model"` forces full-model state and increases communication and memory.

For adapter exchange, NVFLARE calls `get_peft_model_state_dict()` and
`set_peft_model_state_dict()` without an adapter name. Both use `default` even
when another adapter is active. Matching keys can therefore hide an exchange
of unchanged weights.

Before comparing keys, check the Trainer's unwrapped PEFT model. For LoRA,
use `status = model.get_model_status()`. Require `status.enabled is True`,
`status.active_adapters == ["default"]`, no merged adapters, and
`status.requires_grad.get("default") is True`. Every other adapter must be frozen.
Stop and report any non-default or multiple active adapters, inconsistent or
unknown state, or training code that switches adapters. Never rename an
adapter or change scope to pass the check.

Construct the server with the same base model and PEFT configuration. Its
`state_dict()` and `load_state_dict()` must export and load the same `default`
adapter using the PEFT helpers above. Compare only the exchanged state.

Use `server_key_prefix` only for a known wrapper namespace. Before simulation,
prepend the configured prefix (default empty) to every outgoing Trainer key
and compare the resulting set directly with `server_model.state_dict().keys()`.
Stripping the prefix from server keys can hide a mix of prefixed and
unprefixed keys. On mismatch, stop, report missing and unexpected keys,
and correct the model construction before retrying.

Some Trainer subclasses own auxiliary reference, reward, critic, or value-head
models in addition to `trainer.model`. Before conversion, inspect which of those
objects are trainable and whether their state participates in aggregation.
Proceed only when the complete federated trainable state is represented by the
patched Trainer's exchanged parameter scope; otherwise ask or fail closed.

Use `ExchangeFormat.PYTORCH` for native tensor dtypes such as BF16. Keep dtype,
precision, quantization, and device-map behavior from source evidence rather
than model-family assumptions. Follow the authorization rules in
`../../nvflare-shared/references/conversion-common.md`, plus the `SKILL.md`
delta covering `trust_remote_code` and offline recovery, for remote code and
download effects.

## Checkpoint Continuity

`restore_state=True` is the default and preserves optimizer, scheduler, RNG, and
Trainer progress through standard Hugging Face checkpoints within one Trainer
process lifecycle. Preserve it unless the process is intentionally relaunched
for each task.

Stop and report any of these incompatible settings.

- `save_only_model=True` with `restore_state=True`;
- `load_best_model_at_end=True`;
- explicit recipe `launch_once=False` with `restore_state=True` — the persistent
  Trainer cannot survive a per-task relaunch. `launch_once` itself is owned by
  `../../nvflare-shared/references/pytorch-family-recipe-construction.md`;
- prebuilt optimizer/scheduler instances with `restore_state=False`;
- checkpoint paths that are not visible to every distributed rank.

Do not promise crash recovery or cross-job checkpoint provenance. With
`restore_state=False`, each round is stateless and Trainer creates fresh
optimizer/scheduler state.

## Distributed Training

This section applies only to a preserved distributed multi-process launch.
Apply the framework-neutral global-rank contract in
`../../nvflare-shared/references/conversion-common.md`; do not add a rank
argument to a standard single-process conversion.

Initialize `torch.distributed` before `flare.patch(trainer)` whenever
`WORLD_SIZE` or `LOCAL_WORLD_SIZE` is greater than one. The public Client API
owns global-rank resolution and rejects a declared multi-process launch when an
initialized process group and global `RANK` are both unavailable, before
creating a Client API context. Keep the generated client rankless instead of
duplicating product logic.
`LOCAL_RANK` selects the local device and may differ from global `RANK` on
multi-node launches; do not pass it as the FLARE rank.

Every rank must execute the same generated sequence of patched methods. If the
source-backed loop evaluates before training, all ranks call
`evaluate()` then `train()`; if the valid loop is train-only, all ranks use that
same train-only sequence.

Rank 0 owns FLARE receive/send; the patch broadcasts tasks and parameters.
Default distributed parameter exchange is in-memory. File exchange is an
explicit optimization and requires a shared `output_dir`. Regardless of
parameter transport, `restore_state=True` requires all ranks to see the same
checkpoint paths.

Replicated DDP is supported. DeepSpeed and FSDP are not supported by this Client
API version. Preserve a source-provided `torchrun`/scheduler launcher; do not
invent node counts, ranks, rendezvous settings, or scheduler commands. When the
selected recipe exposes a command prefix, carry the observed `torchrun` command
through that product parameter; use per-site configuration when launcher values
differ by site. Before reporting DDP validated, run a two-process `torchrun`
conversion case and verify that both processes reach the patched lifecycle with
distinct global ranks `0` and `1`, matching the product-resolved Client API
ranks.
