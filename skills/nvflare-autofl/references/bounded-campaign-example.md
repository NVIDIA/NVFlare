# Bounded Two-Candidate Example

For "try two approaches", first obtain [simulation isolation confirmation and command approval](../SKILL.md#permissions-and-production-safety).
Use the [runner instructions](../SKILL.md#instructions) for the command format.
Simulation runs the job with the runner's host privileges and changes workspace files.
Read each response before choosing the next action.

1. Initialize with `--metric accuracy --env sim --confirm-isolation --max-candidates 2`.
   The baseline leaves both candidate slots available.
2. Prepare the first draft with `--name smaller_step` and `--hypothesis "A lower learning rate may reduce oscillation"`.
   Adjust the learning rate in the draft within the allowed bounds. Evaluate with
   `--manifest` pointing to that draft's manifest and `--confirm-isolation`.
3. Check the ledger and remaining budget. If one slot remains and the campaign can
   continue, prepare a second, distinct hypothesis and edit the new draft.
   Evaluate with the second manifest and `--confirm-isolation`.

After the second evaluated candidate, campaign state reports `candidate_cap_exhausted` with
`final_response_allowed=true`; write the final summary from `autofl_report.md`.

Abandoned drafts (`status=abandoned`) never consume the cap; only evaluated candidates
(`keep`, `discard`, or `crash` ledger rows) count against `--max-candidates`.
