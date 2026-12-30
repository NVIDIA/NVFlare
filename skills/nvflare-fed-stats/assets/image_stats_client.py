# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Template for an image-intensity federated statistics client.

When a site runs it inside a FedStatsRecipe job, this component reads the site's local
images and supplies per-site counts and intensity histograms for aggregation.
This file implements only the image client. CSV loading is implemented in
``df_stats_client.py``; recipe configuration and validation are documented in
the skill's separate reference guides.

Adapt this template when generating the client:
- swap ``_load_image`` for the format the site actually holds: PIL covers
  PNG/JPEG/BMP/TIFF; DICOM needs ``pydicom`` (or MONAI's ITK reader), NIfTI
  needs ``nibabel`` — preflight the import for the chosen loader and fail
  closed on a missing dependency;
- ``count`` is the number of discovered image files; unreadable files are
  detected up front by a full-decode verification in ``initialize()`` so
  ``failure_count`` (which must be configured explicitly to appear in
  output) is correct from the first statistics round. Both passes use
  ``_load_image``. Map format-specific decode failures to OSError and
  let unexpected loader and computation errors propagate. If a
  file fails later, the histogram output is computed only from still-readable
  files and the updated ``failure_count`` lets the standard privacy filters
  withhold output based on the honest effective count. Round-two failure counts
  are collected after histogram decoding, and Global sums the contributions
  that pass privacy filtering, including their initial and late failures.
  Do not skip the initial full-decode pass;
- scalar grayscale intensities retain their stored depth; color and palette
  images are converted to 8-bit grayscale before histogramming. State that
  policy in the report (per-channel statistics are not supported here);
- parameterize the data location by site identity; use the same regular
  files within the site for inspection and simulation, skipping symlinks.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.statistics_spec import Bin, DataType, Feature, Histogram, HistogramType, Statistics
from nvflare.app_common.statistics.statistics_config_utils import get_histogram_edges, validate_histogram_edges

# ADAPTATION POINT: extend with the site's actual formats (e.g. ".dcm",
# ".nii", ".nii.gz") when swapping _load_image for the matching loader; the
# dataset block's per-site image_formats says which formats are present.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _is_png_profile_error(exc: IndexError) -> bool:
    # Pillow reads past a truncated iCCP chunk if its compression byte is missing.
    # Identify the failing parser without matching exception text or rereading the image.
    from PIL import PngImagePlugin

    origin = exc.__traceback__
    while origin.tb_next is not None:
        origin = origin.tb_next
    return origin.tb_frame.f_code is PngImagePlugin.PngStream.chunk_iCCP.__code__


class ImageIntensityStatistics(Statistics):
    def __init__(self, data_root_dir: str, dataset_name: str = "data"):
        """Local pixel-intensity statistics generator for image folders.

        Args:
            data_root_dir: root directory holding one subdirectory per site.
            dataset_name: dataset label used in the output.
        """
        super().__init__()
        self.data_root_dir = data_root_dir
        self.dataset_name = dataset_name
        self.image_paths: Optional[List[Path]] = None
        # failed paths are deduplicated so a retried histogram() call cannot
        # count the same unreadable file twice
        self.failed_paths: set = set()

    def initialize(self, fl_ctx: FLContext):
        site_name = fl_ctx.get_identity_name()
        if not site_name or site_name in (".", "..") or Path(site_name).name != site_name:
            raise ValueError(f"Invalid site name {site_name!r}")
        data_root = Path(self.data_root_dir).expanduser().resolve()
        site_dir = data_root / site_name
        if site_dir.is_symlink() or site_dir.resolve() != site_dir or not site_dir.is_dir():
            raise ValueError(f"Image site {site_name!r} must be a non-symlink directory under the data root")

        def raise_walk_error(error: OSError) -> None:
            raise error

        # ADAPTATION POINT: use the recursive walk for folder layouts.
        # For a datalist designated by the user for layout, replace discovery
        # with the selected regular files within the site's directory and
        # exclude symlink files and directories, as in the folder walk.
        # An enumeration error means the site inventory is incomplete.
        image_paths = []
        for directory, _, file_names in os.walk(site_dir, onerror=raise_walk_error, followlinks=False):
            for name in file_names:
                path = Path(directory) / name
                if name.lower().endswith(IMAGE_EXTENSIONS) and not path.is_symlink() and path.is_file():
                    image_paths.append(path)
        if not image_paths:
            raise ValueError("No image files found in the site directory")
        image_paths.sort()
        # Decode pixels before first-round privacy filtering. Header checks miss corrupt pixel data.
        failed_paths = set()
        for path in image_paths:
            try:
                self._read_image(path)
            except (OSError, EOFError):
                failed_paths.add(path)
        self.image_paths = image_paths
        self.failed_paths = failed_paths
        self.log_info(
            fl_ctx,
            f"site {site_name}: {len(self.image_paths)} image files, {len(self.failed_paths)} unreadable",
        )

    def _read_image(self, path: Path) -> np.ndarray:
        # Check again before decoding in case a file or directory was replaced.
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise OSError("Image must remain a non-symlink regular file under its site directory")
        return self._load_image(path)

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        # ADAPTATION POINT: replace with the loader for the site's format
        # (pydicom for DICOM, nibabel for NIfTI); keep the returned array as
        # raw intensities.
        from PIL import Image, TiffImagePlugin

        try:
            with Image.open(path) as image:
                # Pillow can pass malformed strip or tile offsets to the decoder as file positions.
                if image.format == "TIFF" and any(
                    not isinstance(offset, int)
                    for tag in (TiffImagePlugin.STRIPOFFSETS, TiffImagePlugin.TILEOFFSETS)
                    for offset in image.tag_v2.get(tag, ())
                ):
                    raise OSError("Invalid TIFF strip or tile offset")
                image.load()
        except IndexError as exc:
            if not _is_png_profile_error(exc):
                raise
            raise OSError("Invalid PNG color profile") from exc
        except (Image.DecompressionBombError, ValueError, SyntaxError) as exc:
            # Count images rejected by Pillow's size limit or malformed chunk checks as unreadable.
            raise OSError("Invalid image data") from exc
        if image.mode == "1":
            # Keep binary samples as 0/1, not the 0/255 produced by L.
            return np.array(image, dtype=np.uint8)
        # Converting scalar I/I;16/F images to L clips or quantizes their
        # intensities and invalidates ranges based on the stored bit depth.
        if image.mode not in ("L", "I", "F") and not image.mode.startswith("I;16"):
            image = image.convert("L")
        return np.array(image)

    def features(self) -> Dict[str, List[Feature]]:
        return {self.dataset_name: [Feature("intensity", DataType.FLOAT)]}

    def count(self, dataset_name: str, feature_name: str) -> int:
        return len(self.image_paths)

    def failure_count(self, dataset_name: str, feature_name: str) -> int:
        return len(self.failed_paths)

    def histogram(
        self,
        dataset_name: str,
        feature_name: str,
        num_of_bins: int,
        global_min_value: float,
        global_max_value: float,
        *,
        bin_edges: Optional[np.ndarray] = None,
    ) -> Histogram:
        if bin_edges is None:
            edges = get_histogram_edges(num_of_bins, (global_min_value, global_max_value))
        else:
            edges = validate_histogram_edges(bin_edges, num_of_bins)
        totals = np.zeros((num_of_bins,), dtype=np.int64)
        previous_failures = len(self.failed_paths)
        for path in self.image_paths:
            if path in self.failed_paths:
                continue  # known-bad since initialize(); do not decode again
            try:
                arr = self._read_image(path)
            except (OSError, EOFError):
                # The task handler collects the updated failure count after histogram decoding.
                self.failed_paths.add(path)
                continue
            counts, _ = np.histogram(arr, bins=edges)
            totals += counts
        if len(self.failed_paths) > previous_failures:
            self.log_warning(
                None,
                f"Excluded {len(self.failed_paths) - previous_failures} newly unreadable images from the histogram",
                fire_event=False,
            )
        bins = [
            Bin(low_value=float(edges[j]), high_value=float(edges[j + 1]), sample_count=int(totals[j]))
            for j in range(num_of_bins)
        ]
        return Histogram(HistogramType.STANDARD, bins)
