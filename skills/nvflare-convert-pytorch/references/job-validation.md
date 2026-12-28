# PyTorch Job Validation Notes

Use `../../nvflare-shared/references/validation-evidence.md` for generic validation status,
commands, blockers, and evidence reporting. Follow step 8 of the PyTorch skill
for missing or inconsistent metric artifacts.

## Failure And Scoped Recovery

Stop the current attempt at the first failed rung, record its command and
error, and do not proceed to later rungs. A supported correction to generated
conversion code or configuration may be made in the same conversion: fix the
identified cause, restart the ladder at the earliest check affected by that
fix, and rerun the failed rung and dependent checks in order. Keep the selected
final validation target and execution mode.
Do not rerun an unchanged failing command or repeat a successful full simulation
just for more evidence. Missing semantics or evaluation inputs, failed dependency
installation, host denials, and unsupported capabilities remain blockers; follow
their existing ask-or-draft rules instead of treating them as repair permission.
If no supported correction is established, report the unvalidated draft and stop.

## PyTorch-Specific Validation

- Validate that received `FLModel.params` load into the PyTorch model through
  `load_state_dict` or a deliberate compatible mapping.
- Validate that outbound `FLModel.params` comes from the trained model's
  `state_dict` and does not include optimizer or dataloader objects.
- Confirm that checkpoint loading, any required metric collection, and device placement still
  work after the Client API conversion.
- When the selected job is expected to emit metrics, confirm that its source-backed
  scalar metrics are sent in `FLModel.metrics` and validate the expected server outputs.
  For an explicitly metrics-free train-only job, metrics and metric files are not
  required merely because a writer is installed. Report metrics as not applicable,
  verify disabled model selection, and use terminal training and configured model
  output evidence. Disabling model selection does not suppress metrics when the
  converted client still sends them.
- For requested final global evaluation, check this simulation's
  `<result_dir>/server/simulate_job/cross_site_val/cross_val_results.json`.
  With the default PyTorch persistor, verify a finite value at
  `results[site]["SRV_FL_global_model.pt"][metric_name]` for every expected site,
  even if `SRV_best_FL_global_model.pt` also appears. For a custom locator,
  use its final model key. Report missing evidence as incomplete. Never
  substitute last-round metrics or scores computed centrally in `job.py`.
- Validate the "Best-Model Metric" contract in
  `../../nvflare-shared/references/pytorch-family-recipe-construction.md`.
  Warnings that the selected validation metric is missing from site metrics
  mean best-model selection is not wired correctly.
- If simulation reports `cannot find handler for Datum Object Type 6` or
  `TENSOR_DOWNLOAD`, inspect generated `job.py` for an incomplete
  tensor-transport/decomposer configuration. Re-run `recipe show` and apply the
  canonical capability profile in
  `../../nvflare-shared/references/pytorch-family-recipe-construction.md`.
  Apply the scoped-recovery rule above without changing execution mode. Do not patch NVFLARE runtime
  modules or register FOBS handlers in generated clients. Treat server disk
  offload as an optimization, not as a codec-registration fix.
- For data-prep changes, confirm the PyTorch `Dataset` or `DataLoader` receives
  the generated per-site path or arguments rather than hard-coded global paths.
- Report PyTorch-specific blockers such as non-serializable model state,
  checkpoint keys that do not match the converted model, transforms that depend
  on unavailable data, or metrics that cannot be serialized into `FLModel`.
