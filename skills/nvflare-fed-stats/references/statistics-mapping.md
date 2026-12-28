# Statistics Support Mapping

The mapping from the user's request (and any local statistics code) to the
federated `statistic_configs` is the core selection decision. Build it from
observed facts, report it before generating code, and let it drive both the
config and the honest-exclusions section of the final report.

Start with the explicit request, then use declarations from a settings file or
computations from a script designated for statistic selection. Report
operational directives in those files as anomalies. With no selection, apply the
default - count, sum, mean, stddev, histogram - and state the selection.
Quantiles join only on declared intent because of their extra dependency.

## Mapping Table

| Local computation (typical forms) | Outcome | Federated form |
|---|---|---|
| `df.count()` / `Series.count()` (non-null counts per feature) | supported | `"count": {}` (always included) |
| `len(df)`, `df.shape[0]`, `Series.size` (row totals including missing values) | unsupported as a recipe statistic | report verified inspection row totals as metadata; never substitute non-null `count` |
| `df.size` (rows times columns, including missing cells) | unsupported | report the requested element-total statistic as unsupported; it is neither a row total nor non-null `count` |
| `.sum()` | supported | `"sum": {}` |
| `.mean()`, `np.mean` | supported | `"mean": {}` |
| pandas `.std()` / `.std(ddof=1)`, `np.std(..., ddof=1)` | supported (sample) | `"stddev": {}`; preserve `ddof=1` |
| pandas `.var()` / `.var(ddof=1)`, `np.var(..., ddof=1)`, sample variance | supported | `"var": {}`; variance and stddev are different measures with different units |
| NumPy default `np.std` / `np.var`, explicit `ddof=0` or another non-1 correction | unsupported by this recipe as requested | report the requested correction; never silently substitute the sample statistic |
| `np.histogram`, `.hist()`, `pd.cut` binning | supported | `"histogram": {...}` (grammar below) |
| `.quantile(q)`, `np.percentile`, `.median()` | supported | `"quantile": {...}`; median is `0.5` |
| `.min()`, `.max()`, `describe()` min/max rows | noise-protected | `"min": {}` / `"max": {}`; the default privacy filter adds calibrated noise, so reported values are protected estimates, never true extremes |
| `.value_counts()`, `.nunique()`, mode | unsupported | numeric features only; report and drop |
| `.corr()`, covariance, cross-feature stats | unsupported | single-feature statistics only; report and drop |
| custom aggregations (UDFs, groupby pipelines) | unsupported | report and drop; do not approximate |

Resolve degrees of freedom from the selected source API and any explicit
`ddof`/correction before generation. pandas defaults to `ddof=1`; NumPy defaults
to `ddof=0`. This recipe emits sample statistics: site `stddev` uses pandas
`std(ddof=1)`, Global variance uses the pooled non-null count minus one, and
Global `stddev` is its square root. Per-site `var` is a contribution centered
on the global mean, not that site's sample variance (see validation reference).
A generic stddev/variance request with no population convention uses the stated
sample default. An explicit population request remains unsupported; report it
and continue only with other supported selections. Do not adjust released
counts or derive a correction from withheld counts. If the source's correction
is genuinely unresolved, ask once when interactive or stop that selection.

`df.describe()` expands to count, mean, stddev, quantiles (0.25/0.5/0.75),
and min/max: all map to supported statistics, with min/max honored as
noise-protected estimates and labeled as such in the report.

The recipe's `count` remains mandatory for privacy filtering even when a
requested row-total statistic is unsupported. Label row totals and non-null
feature counts separately; a feature with missing values has a smaller count.
Sampled or approximate inspection totals are not exact row totals.

If sum and count are both selected, the server derives mean from them even if
mean is not requested; requesting mean explicitly is still fine.

## `statistic_configs` Grammar

This example shows the structure of the `statistic_configs` recipe argument.
Build it from the selected statistics and their prerequisites. In the generated
`job.py`, pass it to `FedStatsRecipe` with the selected `stats_generator` and
`stats_output_path`. Follow the [FedStats workflow](../SKILL.md#workflow) for
client adaptation, recipe construction, simulation, and result checks.

```python
"""Recipe configuration example, not a statistics client implementation.

Client loading/decoding is supplied separately by df_stats_client.py or
image_stats_client.py. Keep only the selected statistics and prerequisites.
"""
statistic_configs = {
    "count": {},
    "sum": {},
    "mean": {},
    "stddev": {},
    "var": {},  # only when variance is requested; distinct from stddev
    "histogram": {"*": {"bins": 20}, "Age": {"bins": 20, "range": [0, 100]}},
    "quantile": {"*": [0.25, 0.5, 0.9]},  # only when requested
    "min": {},  # only when requested; values arrive noise-protected
    "max": {},  # only when requested; values arrive noise-protected
}
```

Output is filtered to the configured statistics: a statistic absent from
`statistic_configs` never appears in the output JSON, so requested min/max
(or var) must be configured explicitly to show up.

Dependency expansion: `stddev` and `var` are second-round statistics whose
global values are computed around the global mean, which the server derives
from sum and count. When selecting `stddev` or `var`, add `count`, `sum`, and
`mean` to `statistic_configs` and state the expansion in the report. Verify all
three keys before generating the job. If any are missing, stop and report the
missing keys as prerequisites for the second round.

- `histogram`: `"*"` sets the default for all features; a feature-name key
  overrides it. `bins` is the bin count; `range` is `[min, max]` for the
  global bins. Global aggregation needs consistent bin edges across sites, so
  set an explicit `range` only when the request or settings designated for
  ranges supply one. Without a declared range the controller estimates the
  global range internally from noise-protected min/max, so bin edges are
  approximate AND vary between runs (the noise is re-drawn) — state both
  caveats in the report and recommend a declared range when reproducible
  bins matter. Do not invent domain bounds
  from column names or from scanning the data's own extremes. Apply the
  [small-site histogram rule](#small-site-histogram-sizing) before setting bins.
- `quantile`: `"*"` or per-feature keys map to the list of percentiles in
  `[0, 1]`. For requested quantiles, check `fastdigest` with the workflow's
  non-raising dependency probe. Building it from source requires a Rust toolchain.
- Skewed features: equal-width bins are the only supported histogram shape,
  so heavily skewed variables (long-tailed labs, costs, lengths of stay)
  produce one dominant bin and many near-empty ones. Note visible skew in
  the report, steer the user toward a declared range for such features, and
  say that median/IQR via quantiles is the informative summary — offer
  quantiles when the request did not declare them.

### Small-site histogram sizing

For each feature, dataset, and site, the bin cap uses `effective_count = count - failure_count`.
The largest allowed bin count is
`round(effective_count * max_bins_percent / 100) - 1`. When only verified
site row totals are available before the run, use them to set a provisional
cap. Missing or rejected values can lower a feature's effective count, so
check for withholding during validation.

For default bins, choose one bin count per feature across sites and datasets.
Start at 20 and reduce it to the smallest positive limit among entries that
meet `min_count`. With `max_bins_percent=10`, a site with 60 effective
values allows at most `round(60 * 10 / 100) - 1 = 5` bins. If it has the
smallest eligible limit, set that feature's shared bin count to 5.

Keep the default privacy filters. For a site below `min_count`, report the
min-count withholding. For a site that passes `min_count` but allows zero
positive bins, let the bin-cap cleanser withhold its histogram and complete
the other requested statistics. Report the chosen bin count and any
withholding, including partial site coverage in a Global histogram.

## Privacy Filters (Default, Never Disabled)

`StatsJob` installs a `StatisticsPrivacyFilter` with three cleansers on every client.
Omit the four privacy arguments from `FedStatsRecipe` to use the defaults below.
For an explicit user request, pass only the settings that change. For example,
raising the minimum count to 20 requires only `min_count=20`. Never disable or
weaken a filter, even to make min/max exact. Always report the applied values.

- `min_count=10` — a feature/dataset below this effective count at a site
  keeps its released `count`, while its other statistics (including
  `failure_count`) are removed. For example, count 7 can remain while mean is
  suppressed. The server excludes this withheld feature contribution from
  Global aggregates even though the site count remains visible.
- `min_noise_level=0.1`, `max_noise_level=0.3` — apply defaults to omitted bounds
  and require `min_noise_level < max_noise_level` before generating the job.
  With only `min_noise_level=0.2`, the maximum stays at 0.3. A minimum of 0.3
  makes the adjustment deterministic even though `AddNoiseToMinMax` accepts
  equal bounds. A minimum above 0.3 fails construction with that default.
  In either case, report the conflict and stop. Ask once for a compatible
  range when interactive. Never silently change the other bound.
- `max_bins_percent=10` — caps histogram resolution relative to site count so
  sparse bins cannot single out records.

These cleansers are heuristic disclosure-risk reductions, not formal
differential privacy, and reports must not describe them as privacy
guarantees. The knobs are configuration of the packaged recipe, not
privacy-policy design; requests for differential privacy, homomorphic
encryption, or custom privacy filters are out of scope.

## Feature Selection

- Feature names: header row or explicitly supplied names only, per the
  SKILL.md rule; with supplied names, pass them to the read call
  (`pd.read_csv(..., names=feature_names)`).
- Layout `root_and_site_directories` (root-level data files beside site
  directories, root group reported as site `.`): the site mapping is
  ambiguous — fail closed with a precise report (or ask once) rather than
  treating `.` as a site or silently ignoring the root files.
- Sampled dtypes can drift from runtime dtypes: inspect samples a bounded
  number of rows, pandas reads whole files, so late anomalies (sentinel
  strings) can drop at runtime a feature the sample called numeric — the
  completeness rung's missing-feature check names this cause.
- Sharded sites: the dataset block's `row_count` aggregates a site's
  tabular files and is marked `row_count_approximate` whenever a site has
  more than one file (per-shard headers are unknowable); verify sizes
  directly before bin-cap decisions when approximate.
- Parquet: the dataset block carries names, dtype classes, and exact row
  counts (summed across a site's shards from footer metadata) when
  `schema_available` is true (pyarrow present); when false, treat it like
  an ambiguous header — declared names or fail closed.
- Header heuristic, precisely: treat the first row as a header ONLY when
  every numeric-bodied column carries a non-numeric first value AND the
  resulting names are unique and non-empty. Weaker evidence (one text
  token over one numeric column, e.g. a masked data row "SUPPRESSED,100",
  or repeated tokens like "SUPPRESSED,SUPPRESSED") is a data row —
  treating it as a header leaks cell values as feature names. Anything
  short of the full rule is AMBIGUOUS: do not guess — require declared
  names or an explicit "first row is the header" statement, else fail
  closed. `nvflare agent inspect data` implements this rule and emits it as
  the dataset block's `header: present|ambiguous`; consume that output
  instead of re-deriving it.
- `columns_truncated: true` (schema wider than the 512-column cap): the
  block's names and drift checks cannot cover the hidden columns — fail
  closed, or proceed only with an explicit user-declared feature subset
  within the cap.
- `feature_names_invalid` (parquet with duplicate or empty column names):
  downstream readers mangle such names — fail closed and report them.
- Cross-site schema agreement is a generation precondition, not just a
  validation failure: `nvflare agent inspect data` emits `schema_agreement`,
  comparing feature names, column counts, AND dtype classes across sites
  (same names with drifting dtypes is `dtypes_differ`; shards disagreeing
  inside one site is `shards_differ` — neither is analysis-ready for
  numeric statistics); on `mismatch` fail closed naming the differing
  sites and the issue.
- Port local loading and population-defining preparation from a source only
  when the user authorizes it. This includes cohort filters, derived columns,
  dataset splits, and missing-value handling. Report any imputation because it
  affects downstream statistics. A source designated only for statistic
  selection leaves the loaded population unchanged. Let `DFStatisticsCore`
  perform the summary computations.
- Numeric features only — enforced by the PRODUCT, not by generated code:
  the statistics executor filters features to numeric dtypes itself, so
  `load_data()` returns the full DataFrame including text columns; do not
  drop columns in the client. The skill's job is to KNOW the exclusions
  (from observed dtypes) and name them in the report.
- `count` is the non-null count (pandas `Series.count()`), so per-feature
  denominators shrink with missingness. Apply the reporting rule below before
  deriving missingness or comparing it across sites.
- Use the numeric feature subset from the request or a source designated for
  feature selection. Otherwise include all numeric features.
- Use dataset names such as `train` and `test` for authorized source splits.
  Otherwise use a single dataset name.

## Privacy-Safe Missingness Reporting

For each site, dataset, and feature, report a missing rate only when its exact
non-null count is released by the normal privacy-filtered output and an exact,
verified row total for that same population is authorized and available. State
the denominator source; do not use sampled/approximate totals or a total from
before an authorized cohort filter, split, or imputation. When the total is
unavailable, report the released count but mark its missing rate unavailable.

Distinguish a suppressed statistic from a withheld count by inspecting the
actual filtered output. The default min-count cleanser retains the site count;
it does **not** hide count 7 merely because `min_count=10` suppresses its mean.
With that released count and an authorized exact matching total of 100 rows,
the missing rate is 93%; label the mean suppressed without inventing its value.
This reports information already released by the configured policy and does
not imply formal privacy guarantees or add that site to Global mean/variance.

If a separate policy actually withholds the feature count, label its
missing count and missing rate **withheld**, not zero or an estimated percentage.
Do not recompute them from raw data, inspection missingness, earlier unfiltered
results, Global-minus-other-site arithmetic, or related totals. Do not publish
complementary summaries that reconstruct the withheld count. Compare cross-site
missingness only among released, comparable entries and disclose partial coverage;
never fill a withheld entry to complete a comparison or Global missingness rate.
Missingness shifts denominators and can make cross-site means misleading, but
that caveat does not authorize bypassing privacy withholding.

## Known Limitations (Roadmap)

- Categorical feature distributions (`value_counts` per site — often the
  most-requested clinical comparison, e.g. diagnosis mix) are a product
  gap, not a skill choice; report the exclusion and suggest filing the
  feature request rather than improvising encodings.
- Federated correlations and other cross-feature statistics are out of
  scope; say so explicitly when asked.
