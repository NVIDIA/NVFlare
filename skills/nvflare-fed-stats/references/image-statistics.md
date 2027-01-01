# Image Dataset Federated Statistics

The image path shares the tabular path's recipe, privacy filters, automatic
execution, and validation ladder; this reference holds everything that
differs. Generate the client from `assets/image_stats_client.py`, not from
the tabular template.

## Detection

`nvflare agent inspect data <path> --format json` classifies image data:
`dataset.modality: image` with a `dataset` block carrying the extension
census, per-site file counts, per-site `image_formats` (pick the loader
from these), and a sampled `pixel_depth` (e.g. `uint8`; stays null for
DICOM/NIfTI, where depth must come from the format-specific loader). For
`.dcm`/`.nii` sites the generated client must extend the template's
discovery extensions and swap `_load_image` for the preflighted loader.
Select the image/tabular path from `dataset.modality` rather than re-deriving
it; `counts_approximate:
true` means the walk hit its file limit — verify site counts directly
before bin-cap decisions. Datalist-JSON layouts may return `dataset: null`.
Count and decode the same image files admitted by inspection and authorized
for each site. For folder layouts, walk each site's directory recursively and
skip symlinks and non-regular files. Adapt the extension filter and loader
together for the formats in the inspected inventory. Read a datalist only
when the user designates it for layout. Use its selected regular files within
the authorized site directories and exclude symlink files and directories.
Verify that each site's count reflects that same selection before simulation.
Companion tabular metadata (a `labels.csv` beside the scans) keeps
the dataset `image` and appears per site as `tabular_companions`: mention
it in the report, never treat it as a statistics target — but offer a
follow-up tabular statistics run over the labels (label shift across
sites is a classic QA question). Genuinely mixed
data — an image-only site among tabular sites, or materially both
modalities — reports `modality: mixed`: read the dataset block, report the
split, and run the two modalities as two separate jobs.

## Supported Statistics (Image)

The image feature is pixel `intensity`; the meaningful statistic set is:

```python
"""Example for verified homogeneous decoded uint8 images only.

Use 20 bins only when the effective cap permits it. Adapt the shared range
and bin count under Histogram Range And Bins below. The client is implemented
by image_stats_client.py.
"""
statistic_configs = {
    "count": {},          # number of image files discovered at the site
    "failure_count": {},  # unreadable/corrupt files; MUST be configured to appear
    "histogram": {"*": {"bins": 20, "range": [0, 256]}},
}
```

- `count` is the number of discovered image files, not pixels; it includes
  unreadable files, which `failure_count` reports.
- `initialize()` fully decodes every file so the site's `failure_count`
  includes initially unreadable files before the first collection. Keep this
  initial verification; it also gives first-round privacy filtering an honest
  effective count. The histogram pass skips known-bad files, deduplicates new
  failures, excludes those files from the histogram, and updates `failure_count`.
  The task handler collects that count **after histogram decoding** in round 2,
  so it includes initial and late failures observed through that pass.
- Log only aggregate failure counts. Omit paths, filenames and decoder messages.
  Count file access and decode failures (`OSError` or `EOFError`). Adapt other
  loaders to translate their specific corrupt-file errors to `OSError`.
  Propagate unexpected loader failures and histogram computation errors.
- The server aggregates `Global.failure_count` from the round-two contributions
  that pass the privacy filters, not an initial-only snapshot. With one initial
  failure and one late failure at otherwise eligible sites, the total is 2.
  Verify the actual returned site values and privacy coverage before describing
  it as complete: contributions withheld by min-count do not enter the Global
  total, and failures after the final decode are outside the observation period.
  Do not add round-one counts to round-two counts or reconstruct withheld values.
- Do not raise from the statistic method for a late file-read failure: the task
  handler catches per-statistic exceptions and can otherwise return partial
  output. Update the deduplicated count and let the standard privacy filters
  screen the histogram using `count - failure_count`. Report released late
  failures as data-quality findings with rerun guidance. Keep initial full-decode
  verification rather than substituting round-two-only discovery for speed.
- mean/sum/stddev/var/quantile/min/max over image sets are not supported by
  this skill version: report them as unsupported for image data rather than
  improvising pixel-pooled implementations.

## Histogram Range And Bins

- Keep the template's optional `bin_edges` keyword. The executor supplies one
  float64 array per feature. Use `np.histogram(arr, bins=edges)` for every
  image and return those same boundaries with the accumulated counts.
  For direct calls without the array, use the template's `get_histogram_edges`
  fallback. Deriving edges from each image can give different grids across sites.
- Choose one shared range from the **decoded representation after all loader
  conversions and calibration**, not a sampled stored bit depth alone. The
  inspector's `pixel_depth` is a routing hint, not proof that every image and
  site uses that representation. Using the same site-local loader, verify
  compatible decoded dtypes, units, and range coverage for the authorized image
  selection at every site before accepting the range. Report compatibility,
  not raw pixels or observed extrema; unreadable images follow the failure-count contract.
- Prefer an explicit user/designated range. Without one, homogeneous decoded
  binary values use `[0, 2]`, unsigned 8-bit uses `[0, 256]`, and unsigned
  16-bit uses `[0, 65536]`. Signed 16-bit uses `[-32768, 32768]`; other signed
  integers use their decoded dtype's full signed limits, never an unsigned
  range. Report the representation and range source without exposing pixels
  or unprotected observed extrema. Color-to-grayscale follows the decoded
  8-bit representation, not the source channel depth.
- Heterogeneous decoded depths/units across sites or files require a shared
  user/designated range and compatible units; do not pick the first sample's
  bounds or silently normalize. Floating-point or calibrated images require
  established bounds from the request/designated settings or documented
  loader transformation; `[0, 1]` is valid only for proven normalized values.
  Without required bounds, ask once when interactive or stop histogram
  generation, reporting the missing range. Do not pool private extrema or
  substitute the tabular protected-min/max path: this image client does not
  implement it. Rescaled DICOM needs a declared range in calibrated units.
- Validate that the chosen range covers the decoded values at every site.
  If it excludes values, stop and resolve the range unless the user explicitly
  requested that restricted domain; in that case label the histogram as
  range-restricted and do not claim full-pixel coverage. Do not silently clip,
  normalize, or count out-of-range pixels as unreadable files.
- Size the histogram from readable images at each site. Verify `site["image_files"]`
  and subtract unreadable files to get `effective_count = count - failure_count`.
  Exclude companion files and never use pixel counts for this calculation.
  With the effective `max_bins_percent`, the largest allowed bin count is
  `round(effective_count * max_bins_percent / 100) - 1`. At the default 10%,
  20 bins first fit at 206 readable images. At 5%, the same 206 images allow
  only 9 bins because the cleanser withholds histograms with 10 or more.
  Start at 20 for default bins and use the smallest positive cap across eligible
  sites and datasets if lower. Follow the [small-site rule](statistics-mapping.md#small-site-histogram-sizing)
  for `min_count`, withholding and reporting.

## Loaders And Dependencies

- pandas is NOT an image-path dependency: probing it on an image run only
  creates dependency noise. The image path needs numpy plus a loader.
- PIL (Pillow) covers PNG/JPEG/BMP/TIFF and is the template default. It
  preserves scalar grayscale samples, including 1-bit values as 0/1,
  16-bit integers, and floating point values, without clipping or normalization. Color and palette images
  become 8-bit grayscale and use that decoded range, regardless of source
  channel depth. State this policy in the report; per-channel statistics are
  not supported in this version.
- DICOM requires `pydicom` (or MONAI's ITK reader); NIfTI requires
  `nibabel`. Use the workflow's non-raising dependency probe for the
  loader of the format present before generating the job. If the loader
  is unavailable, stop and report the product error. Any format
  whose loader yields a pixel array is supported — the loader is the only
  gate.
- CT DICOM correctness: stored values become Hounsfield Units only after
  `RescaleSlope * value + RescaleIntercept`; apply the rescale in the
  loader and use a declared HU range (e.g. `[-1024, 3072]`) — never
  histogram raw stored values as calibrated intensities.
- Count semantics for medical formats: `count` is files, which for DICOM
  series means slices (not studies/patients) and for NIfTI means whole
  volumes; say which in the report. Cross-site intensity histograms also
  confound scanner/protocol calibration with population differences —
  include that caveat alongside the case-mix one.

## Validation Specifics

The ladder is unchanged; the statistics rungs adapt as below. Runtime
facts (where output lands, execute semantics) come from
`stats-job-validation.md` — load it instead of reading NVFLARE library
source; the output JSON is written under
`<workspace>/<job-name>/server/simulate_job/<stats_output_path>`.

The statistics rungs:

- **Completeness** — the output hierarchy is
  `{"intensity": {statistic: {site: {dataset: value}}}}` with every site
  plus `Global` under each configured statistic; histogram leaves are
  lists of `[low, high, count]` triples, counts are plain integers —
  probe the actual JSON shapes before parsing (ephemeral commands only).
- **Parity (harness-owned, not performed by the skill)** — for offline
  verification: recompute one site's histogram independently (same
  loader, same grayscale conversion, same bins/range) and compare bin
  counts exactly; `Global` histogram bins equal the element-wise sum of
  the site bins, and `Global` count the sum of site counts.
- **Range coverage** — verify the configured shared bounds against the decoded
  representation at all sites, including signed values and calibrated units;
  confirm any intentionally restricted domain is disclosed.
- **Failure reporting** — nonzero `failure_count` at a site is a data-quality
  finding to report (corrupt or unreadable files), not a run failure; the
  affected images are simply absent from that site's histogram.
  If a directory cannot be enumerated, the site fails initialization because
  its image inventory is incomplete. Restore access before rerunning.

Report shape follows the tabular path (aggregates only — bin counts and
file counts, never pixel data or file-name listings that could identify
patients), with the same case-mix caveat for `Global`.
