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

Adapt the shared range under Histogram Range And Bins below. The client is
implemented by image_stats_client.py.
"""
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
  before the server's first collection and the `Global` row accumulates
  them. A file failing AFTER verification (mutated or transiently
  unreadable between rounds) is added to `failure_count` during the
  histogram pass, the histogram excludes that file, and the returned
  second-round payload lets the standard min-count/bin-cap filters screen
  the output against the honest effective count. Do not raise from the
  statistic method for this condition: the statistics task handler catches
  per-statistic exceptions and can otherwise return partial output. This
  product-side exception/filter ordering is tracked with NVFlare issue
  #4876. Report the late failure as a data-quality finding with rerun
  guidance. Keep full-decode verification before round 1; do not substitute
  round-2-only failure discovery to save time. The standard Global failure
  total uses first-round contributions and cannot be repaired by disclosure.
  If a later read fails, report Global `failure_count` as the initial verified
  total, not a complete final failure total; show later site counts only if
  released and identify incomplete late-failure coverage without reconstructing
  withheld counts. Keep that limitation even when other aggregates validate.
- mean/sum/stddev/var/quantile/min/max over image sets are not supported by
  this skill version: report them as unsupported for image data rather than
  improvising pixel-pooled implementations.

## Histogram Range And Bins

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
- The bin-cap cleanser compares bins to the site's *image count* (not pixel
  count): bins must be under round(10% of effective count), so 20 bins
  first passes at 206 readable images per site. Size the default bin count
  using the dataset block's `site["image_files"]` — NOT `data_files`,
  which also counts companion label files — against the smallest site,
  and state the choice, exactly as in the tabular path.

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
