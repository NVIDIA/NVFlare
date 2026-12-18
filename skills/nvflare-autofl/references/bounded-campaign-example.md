# Bounded Two-Candidate Example

For "try two approaches", first obtain [simulation isolation confirmation and command approval](../SKILL.md#permissions-and-production-safety).
Use `--max-candidates 2` to count two candidates beyond the baseline.
Use the absolute paths from the [runner instructions](../SKILL.md#instructions).
Run one action at a time, checking the response and editing each draft before evaluation.

```bash
"$PYTHON" "$RUNNER" initialize "$JOB" --metric accuracy --env sim --confirm-isolation --max-candidates 2
"$PYTHON" "$RUNNER" prepare "$JOB" --name <candidate-1> --hypothesis "<expected improvement>"
"$PYTHON" "$RUNNER" evaluate "$JOB" --manifest <first_candidate_manifest.json> --confirm-isolation
"$PYTHON" "$RUNNER" prepare "$JOB" --name <candidate-2> --hypothesis "<expected improvement>"
"$PYTHON" "$RUNNER" evaluate "$JOB" --manifest <second_candidate_manifest.json> --confirm-isolation
```

After the second evaluated candidate, campaign state reports `candidate_cap_exhausted` with
`final_response_allowed=true`; write the final summary from `autofl_report.md`.

Abandoned drafts (`status=abandoned`) never consume the cap; only evaluated candidates
(`keep`, `discard`, or `crash` ledger rows) count against `--max-candidates`.
