# Image Dataset Federated Statistics

The image path shares the tabular path's recipe, privacy filters, automatic
execution, and validation ladder; this reference holds everything that
differs. Generate the client from `assets/image_stats_client.py`, not from
the tabular template.

## Detection

Before inspection, verify that `<path>` is the user-designated dataset directory.
Tell the user that the command walks that directory and may sample supported
image headers. It prints the metadata below as JSON to stdout, which the host
may capture in tool logs. Redact sensitive paths and identifiers when sharing
inspection results or logs. If sizing a default histogram requires a separate
readability check, disclose that it decodes site images locally.

Before simulation, tell the user which NVFLARE workspace will hold the output.
The simulator reads the site images and writes aggregate statistics JSON and
logs under that workspace.

`nvflare agent inspect data <path> --format json` classifies image data:
`dataset.modality: image` with a `dataset` block carrying the extension
census, per-site file counts, per-site `image_formats` (pick the loader
from these), and a sampled `pixel_depth` (e.g. `uint8`; stays null for
DICOM/NIfTI, where depth must come from the format-specific loader). For
`.dcm`/`.nii` sites the generated client must extend the template's
discovery extensions and swap `_load_image` for the preflighted loader.
Select the image/tabular path from `dataset.modality` rather than re-deriving
it; `counts_approximate:
true` means the walk hit its file limit. For histogram sizing, use a
sufficiently bounded `--max-files` value or enumerate the supported image
files in each site's configured directories to get a complete inventory.
Datalist-JSON layouts may return `dataset: null`;
read the datalist as declared layout evidence in that case. Companion tabular
metadata (a `labels.csv` beside the scans) keeps
the dataset `image` and appears per site as `tabular_companions`: mention
it in the report, never treat it as a statistics target — but offer a
follow-up tabular statistics run over the labels (label shift across
sites is a classic QA question). Genuinely mixed
data — an image-only site among tabular sites, or materially both
modalities — reports `modality: mixed`: read the dataset block, report the
split, and run the two modalities as two separate jobs.

## Supported Statistics (Image)

Pass this `statistic_configs` mapping to `FedStatsRecipe` when building the
image job. The image client supplies the pixel `intensity` feature.

```python
# Image-statistics configuration example for the image client in a generated FedStats job.
statistic_configs = {
    "count": {},          # number of image files discovered at the site
    "failure_count": {},  # unreadable/corrupt files; MUST be configured to appear
    "histogram": {"*": {"bins": 20, "range": [0, 256]}},
}
```

- `count` is the number of discovered image files, not pixels; it includes
  unreadable files, which `failure_count` reports.
- `failure_count` is correct from round 1: `initialize()` verifies every
  file with the same full-decode operation the histogram uses, so
  unreadable files (broken headers AND broken pixel data) are counted
  before the server's first collection. `Global` count and failure count
  include sites that pass the minimum effective-count policy. A file failing
  after verification (mutated or transiently
  unreadable between rounds) is added to `failure_count` during the
  histogram pass, the histogram excludes that file, and the returned
  second-round payload lets the standard min-count/bin-cap filters screen
  the output against the honest effective count. Do not raise from the
  statistic method for this condition: the statistics task handler catches
  per-statistic exceptions and can otherwise return partial output. This
  product-side exception/filter ordering is tracked with NVFlare issue
  #4876. Report the late failure as a data-quality finding with rerun
  guidance. Very large datasets may trade the double-decode for
  round-2-only discovery; say so in the report.
- mean/sum/stddev/var/quantile/min/max over image sets are not supported by
  this skill version: report them as unsupported for image data rather than
  improvising pixel-pooled implementations.

## Histogram Range And Bins

- Choose the range for the intensities the loader returns. Use the sampled
  `pixel_depth` and the loader policy as evidence. Use `[0, 2]` for binary
  grayscale intensities (0 and 1) and `[0, 256]` for 8-bit
  grayscale, including converted color images, `[0, 65536]` for preserved
  unsigned 16-bit grayscale, and `[0, 1]` for normalized floats. For preserved
  signed integers, use the decoded type's full range when all sites have the
  same type. For unnormalized floats or mixed depths, use a shared range
  established by the data format, source configuration, or the user. If no
  shared range can be established, report the missing range before running.
  An explicit range from the user or a user-designated settings file takes
  precedence.
- Size the default bin count using the smallest verified readable image count
  across sites. Use `site["image_files"]` for the inventory because it excludes
  companion labels. Compute the effective count as `count - failure_count` from
  a full decode with the histogram loader, as the image client does in
  `initialize()`. With the default cleanser, bins must be strictly below
  `round(effective_count * 10 / 100)`. For example, 206 discovered images with
  one unreadable file allow at most 19 bins. Report the chosen bin count and
  any site where the cap withholds a histogram.

## Loaders And Dependencies

- pandas is NOT an image-path dependency: probing it on an image run only
  creates dependency noise. The image path needs numpy plus a loader.
- Pillow covers PNG/JPEG/BMP/TIFF. The template preserves grayscale modes
  including binary 0/1, 16-bit, integer, and float intensities and converts color images
  to 8-bit grayscale. State the applicable policy in the report.
- DICOM requires `pydicom` (or MONAI's ITK reader); NIfTI requires
  `nibabel`. Preflight the import for the format actually present before
  generating the job, exactly like the fastdigest rule: on failure, fail
  closed with the product error, never silently skip files. Any format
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
  counts exactly. `Global` histogram bins sum the included site histograms,
  and `Global` count sums the counts of sites passing the minimum count filter.
- **Failure reporting** — nonzero `failure_count` at a site is a data-quality
  finding to report (corrupt or unreadable files), not a run failure; the
  affected images are simply absent from that site's histogram.

Report shape follows the tabular path (aggregates only — bin counts and
file counts, never pixel data or file-name listings that could identify
patients), with the same case-mix caveat for `Global`.
