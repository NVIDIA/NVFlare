# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import os
from typing import Optional

import numpy as np
from monai.data import PILReader, load_decathlon_datalist
from monai.transforms import LoadImage
from PIL import Image

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.statistics_spec import Bin, DataType, Feature, Histogram, HistogramType, Statistics
from nvflare.app_common.statistics.statistics_config_utils import get_histogram_edges, validate_histogram_edges


class ImageStatistics(Statistics):
    def __init__(self, data_root: str = "/tmp/nvflare/image_stats/data", data_list_key: str = "data"):
        """local image statistics generator .

        Args:
            data_root: directory with local image data.
            data_list_key: data list key to use.
        Returns:
            a Shareable with the computed local statistics`
        """
        super().__init__()
        self.data_list_key = data_list_key
        self.data_root = data_root
        self.data_list = None
        self.client_name = None

        self.loader = None
        self.failure_images = 0
        self.fl_ctx = None

    def initialize(self, fl_ctx: FLContext):
        self.fl_ctx = fl_ctx
        self.failure_images = 0
        self.client_name = fl_ctx.get_identity_name()
        self.loader = LoadImage(image_only=True)
        # Count one brightness value per pixel, including images stored as RGB.
        self.loader.register(PILReader(converter=lambda image: image.convert("L") if image.mode == "RGB" else image))
        self._load_data_list(self.client_name, fl_ctx)

        if self.data_list is None:
            raise ValueError("data is not loaded. make sure the data is loaded")

    def _load_data_list(self, client_name, fl_ctx: FLContext) -> bool:
        dataset_json = glob.glob(os.path.join(self.data_root, client_name + "*.json"))
        if len(dataset_json) != 1:
            self.log_error(
                fl_ctx, f"No unique matching dataset list found in {self.data_root} for client {client_name}"
            )
            return False
        dataset_json = dataset_json[0]
        self.log_info(fl_ctx, f"Reading data from {dataset_json}")

        data_list = load_decathlon_datalist(
            data_list_file_path=dataset_json, data_list_key=self.data_list_key, base_dir=self.data_root
        )
        self.data_list = {"train": data_list}

        self.log_info(fl_ctx, f"Client {client_name} has {len(data_list)} images")
        return True

    def pre_run(
        self,
        statistics: list[str],
        num_of_bins: Optional[dict[str, Optional[int]]],
        bin_ranges: Optional[dict[str, Optional[list[float]]]],
    ):
        return {}

    def features(self) -> dict[str, list[Feature]]:
        return {"train": [Feature("intensity", DataType.FLOAT)]}

    def count(self, dataset_name: str, feature_name: str) -> int:
        image_paths = self.data_list[dataset_name]
        return len(image_paths)

    def failure_count(self, dataset_name: str, feature_name: str) -> int:

        return self.failure_images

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
        failures = 0
        counts = np.zeros(num_of_bins, dtype=np.int64)
        for entry in self.data_list[dataset_name]:
            try:
                image = self.loader(entry["image"])
            except (OSError, EOFError, RuntimeError, ValueError, Image.DecompressionBombError) as exc:
                failures += 1
                self.logger.warning("Skipping unreadable image %s (%s)", entry["image"], type(exc).__name__)
                continue
            counts += np.histogram(image, bins=edges)[0]

        # A retried task replaces the previous pass's count, including when every file failed.
        self.failure_images = failures
        bins = [Bin(low_value=edges[i], high_value=edges[i + 1], sample_count=count) for i, count in enumerate(counts)]
        return Histogram(HistogramType.STANDARD, bins)
