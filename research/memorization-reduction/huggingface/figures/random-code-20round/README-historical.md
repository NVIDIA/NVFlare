# Historical random-code demonstration

These are the unchanged December 7, 2026 results at source revision
[`9020b72f8`](https://github.com/holgerroth/NVFlare/commit/9020b72f8b230294bbc630cd495c1ec3ac4a8432):
two clients, 20 rounds, seed 17, TRAP weights 0, 0.5 and 2.
The task predicts random codes; its token accuracy measures secret memorization,
not useful field extraction. The mixed-task walkthrough supersedes it as the
default teaching example.

## Reading the matched comparison

| Final global metric | CE only | TRAP 0.5 | TRAP 2 |
| --- | ---: | ---: | ---: |
| Likelihood AUROC | 0.996094 | 1.000000 | 0.523438 |
| TRA AUROC | 0.996094 | 1.000000 | 0.546875 |
| Completion CE | 9.6080 | 9.1165 | 6.4495 |
| Token accuracy | 40.49% | 38.04% | 9.20% |

![Historical random-code results](audit-example.png)

![Historical client progression](audit-progress.png)

The stronger penalty reduced final membership separation at substantial cost to
code prediction. Some client audits had below-chance directional AUROC; reversing
the attack direction still separates those records. This is neither a useful-task
utility result nor a privacy guarantee.

The [123 aggregate rows](audit-example.csv), [acceptance receipt](audit-example-validation.json)
and [original plotting script](plot_audit_example.py) are preserved. The
[validation report](../../SDK_VALIDATION.md#twenty-round-readme-walkthrough-on-h100-december-7-2026)
retains runtime, resource and acceptance details. The
[original complete README](https://github.com/holgerroth/NVFlare/blob/3dc24d58db97c9b1a25dc2df74e6d14256c4ce70/research/memorization-reduction/huggingface/README.md)
provides the historical commands and interpretation.
