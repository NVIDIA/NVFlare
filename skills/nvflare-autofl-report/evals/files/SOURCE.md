# Fixture source

`job/` contains the archived evidence from running the synthetic NumPy demo in
`skills/nvflare-autofl/evals/files/demo/` through the Auto-FL campaign runner.
The campaign evaluated two source edits after recording literature event
`lit-0001` and was then marked stopped. The larger update step tied the baseline
at 0.6875 and was discarded. Learning a bias increased validation accuracy to
0.9375 with the same splits and round count.

The archive retains the measured ledger, state, run metrics, manifests, and
patches. Workspace paths are relative to the archive and command lines use
`python3` in place of the original interpreter path.
