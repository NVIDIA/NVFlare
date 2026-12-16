# Bounded Two-Candidate Example

For "try two approaches", first obtain [simulation isolation confirmation and command approval](../SKILL.md#permissions-and-production-safety).
Use `--max-candidates 2` to count two candidates beyond the baseline.

```bash
python "$RUNNER" initialize ./job.py --metric accuracy --env sim --confirm-isolation --max-candidates 2
python "$RUNNER" prepare ./job.py --name <candidate-1> --hypothesis "<expected improvement>"
python "$RUNNER" evaluate ./job.py --manifest <candidate_manifest.json> --confirm-isolation
python "$RUNNER" prepare ./job.py --name <candidate-2> --hypothesis "<expected improvement>"
python "$RUNNER" evaluate ./job.py --manifest <candidate_manifest.json> --confirm-isolation
```

After the second evaluated candidate, campaign state reports `candidate_cap_exhausted` with
`final_response_allowed=true`; write the final summary from `autofl_report.md`.

Abandoned drafts (`status=abandoned`) never consume the cap; only evaluated candidates
(`keep`, `discard`, or `crash` ledger rows) count against `--max-candidates`.
