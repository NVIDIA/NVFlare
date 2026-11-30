# Audit log improvements, part 7 — model inventory and selection

A model inventory is a list or mapping of saved models offered by a storage
component. This increment follows the
[named-model lookup coverage](audit_model_evaluation_coverage.md) and the
[evaluation execution and result coverage](audit_evaluation_results_coverage.md).
It records the inventory call and selected decisions about which model to
prepare for evaluation.

## Record format

The existing eight string-valued fields and Coordinated Universal Time
timestamps apply. The actor is `unknown`. Each operation copies the local job
and scope before calling application code. An approved local parent record
identifier is retained when both match the active context.

Names, paths, inventory entries, model values, evaluation measurements,
application error codes and exception text stay out of the records. Optional
fields are omitted when unavailable. A record may share a parent with other
records without identifying a particular model across operations.

## Events

Action names use the category `model`, operation `inventory` or `selection`,
and an outcome, separated by periods. Fixed details in `message` use an equals
sign between each detail name and value.

- The `inventory` operation begins when the built-in NumPy file, PyTorch file,
  or TensorFlow storage component enumerates models. It can return an empty
  mapping (`empty`), return at least one entry (`entries_returned`), or raise.
  Existing path checks and PyTorch storage initialization retain their
  behavior. Enumeration does not establish that a model can be read.
- Server `selection` begins when the legacy cross-site evaluation controller
  asks its configured locator for candidate names. The `list_candidates`
  stage records the call returning or raising. The `prepare_candidate` stage
  records the first candidate installed in the controller's local state. This
  fact remains if a later candidate is rejected. The operation reports
  `prepared` or `empty` when it returns normally.
- Client `selection` tries the requested saved model, then its existing
  inventory fallback and submission executor. A `candidate_chosen` record
  describes the inventory match before its lookup. A `fallback` record
  describes the attempt to invoke the executor. A returned status identifies
  the source of the model prepared in local state.

The server's existing rejections appear as `unusable_candidate` when the
locator returns an unusable value, or `candidate_storage_failed` when the
preparation helper raises. The controller still processes its candidate
sequence in order.

Client inventory selection records `preferred_best_match` for the last
matching entry under the existing name-based preference, or
`first_inventory_entry` for its fallback. Neither label establishes model
quality. Executor attempts use one of `persistor_unavailable`,
`invalid_persistor`, `stored_model_unavailable`, or `persistor_error`.
Client rejection reasons are `no_executor`, `executor_handling_error`, and
`executor_rejected`. Prepared statuses are `requested_prepared`,
`preferred_prepared`, `first_prepared`, and `executor_prepared`. A prepared
status describes local handling rather than transfer or evaluation.

## Boundaries and validation

Inventory creation and named retrieval remain separate observations. An
inventory call within retrieval can return entries even if the later read
fails. Server and client selection use any existing caller collection. They
leave standalone retrieval operations free to finish their own audit writes
during a long candidate sequence or a custom executor call. The server
records only the first successful preparation in its candidate sequence.

Existing recording failure handling, optional references, and intentional
simulator silence apply. This increment covers the listed storage components
and evaluation entry points. Custom storage paths that bypass them and
arbitrary application selection logic remain outside this increment.

Component tests exercise empty and populated inventories, failed enumeration,
fallback and partial preparation, and exclusion of private values. The live
direct and relayed cases verify selection and named retrieval of the saved
server model and the existing client evaluation and audit evidence.
