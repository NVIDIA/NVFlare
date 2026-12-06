# Site Data And Path Handling

Load this reference when a conversion must generate site partitions, resolve a
relative source data path, or give sites different data locations. The
always-applicable data-location invariants live in the "Data Location" section
of `conversion-common.md`; this reference adds the detailed mechanics.

## Site Data Partitioning

Preserve an existing user-provided site split. If no split exists, create
deterministic site-local training partitions unless the user explicitly asks all
sites to train on shared data. Prefer a seeded shuffle and use a stratified split
when classification labels are available. Do not default to stride or contiguous
splits because ordered data can produce biased sites.

For pandas `DataFrame` inputs, split positional row indices first, then build
each site frame with `df.iloc[positions]` or equivalent. Do not apply generic
array chunking directly to a `DataFrame`; library versions can return chunks
that no longer behave like data frames.

Make every array passed to an in-place shuffle writable. For a label-stratified
NVFLARE training split, copy the positions for each label, shuffle them with a
seeded `rng`, and divide them across the job's configured `sites`. Rotate the
starting site so remainder rows from rare labels are distributed across
sites. Check that every site has training rows before building the job.

```python
# Site-data example for a conversion that partitions training rows across sites.
if not sites or len(frame) < len(sites):
    raise ValueError("Need at least one training row per site.")

site_positions = [[] for site in sites]
start = 0
for group in frame.groupby(label_column, sort=False, observed=True, dropna=False).indices.values():
    positions = group.copy()
    rng.shuffle(positions)
    for index, rows in enumerate(np.array_split(positions, len(sites))):
        site_positions[(start + index) % len(sites)].extend(rows)
    start = (start + len(positions)) % len(sites)

if any(not rows for rows in site_positions) or sum(map(len, site_positions)) != len(frame):
    raise ValueError("Site partitions must be nonempty and cover all training rows.")
site_training_rows = {site: frame.iloc[rows] for site, rows in zip(sites, site_positions)}
```

Do not shuffle a possibly read-only array returned by `Index.to_numpy()`, and do
not pass positional indices to `DataFrame.loc`.

Report the split policy, seed, site count, and any reason stratification was not
used. Do not copy private site data into generated artifacts unless the user
explicitly requests it.

## Data Location

Apply the `conversion-common.md` "Data Location" invariants first: a configurable
`train_args` value or `per_site_config` entry, never a path hardcoded in
`client.py`, and never a path into the run workspace. Keep it site-overridable so
the conversion ports to real multi-site deployment, where each site's data lives
at a different location.

Classify each detected input before adapting `job.py`, preserving the source's
argument name and semantics:

- For a source-project-relative local file or directory, resolve it in `job.py`
  against an explicit absolute source-project root before Recipe construction.
  Hugging Face conversions use the maintained `resolve_source_local_path()`
  helper and pass that root through its `source_root` argument. Use `SOURCE_DIR`
  as that root only when the generated `job.py` is colocated with the inspected
  source project. When a read-only source root forces generated files elsewhere,
  pass the original inspected root through a configurable job-level value; never
  substitute the generated output directory or the caller's working directory.
- Preserve an absolute local file or directory path; the helper accepts it
  without prefixing the explicit source root.
- Pass a per-site path through `per_site_config`. Do not resolve it on the
  central authoring machine.
- Do not pass a Hugging Face Hub identifier or URL through a filesystem
  resolver.
- When the source has no file or directory argument, generate no path-specific
  option, helper call, or Recipe argument.

If source inspection finds a local `dataset_path` argument, keep its name when
adapting the Hugging Face `job.py` template. Add the option to the job's CLI and
extend `build_recipe` to forward the resolved path in the recipe's `train_args`.
The example uses a generated job colocated with the inspected source project.

```python
# Data-path example for a converted job.py. Keep the source project's dataset option.
parser.add_argument("--dataset_path", type=Path, default=DEFAULT_DATASET_PATH)
# Parse after registering all of the job's CLI options.
args = parser.parse_args()
dataset_path = resolve_source_local_path(args.dataset_path, source_root=SOURCE_DIR)

recipe = build_recipe(
    name=args.name,
    model_name_or_path=args.model_name_or_path,
    num_clients=args.num_clients,
    num_rounds=args.num_rounds,
    # Retain any other recipe options from the conversion.
    dataset_path=dataset_path,
)
```

For a read-only source root and a separate generated directory, expose or
otherwise preserve the inspected absolute source root in `job.py` and pass it as
`source_root`. Do not silently default it to the directory containing the
generated `job.py`.

Pass the resolved value through `train_args`; the client must consume it
unchanged. Do not reinterpret it relative to packaged `client.py`, the export
directory, or the simulator process working directory. Validate relative-path
conversions from a fresh caller working directory outside the source project.

When `per_site_config` supplies `train_args`, each site value completely
replaces recipe-level `train_args`; it is not a fragment to merge. Compose the
shared options and site data path into every override. Apply
`set_per_site_config(recipe, config)` immediately after recipe construction
and before registering client files or components. Follow
`pytorch-family-recipe-construction.md` for the complete override contract.

For a path review, show the absolute default in recipe-level `train_args` and
the site's complete replacement string. Propose constructing the recipe from
outside the source directory and checking the transmitted default against the
original source root. Preserve the site-local path as supplied in the override.
Keep the review to expected arguments and validation steps.
