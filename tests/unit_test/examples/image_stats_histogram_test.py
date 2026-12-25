# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""The image statistics client has to answer the grid the controller asks for."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.statistics.numeric_stats import get_global_stats

REPO_ROOT = Path(__file__).resolve().parents[3]
CLIENT_PATH = REPO_ROOT / "examples/advanced/federated-statistics/image_stats/client.py"
NUM_BINS = 20
BIN_RANGE = (0.0, 256.0)


def _load_client():
    """Import the example client without the optional monai dependency it loads images with."""
    monai = types.ModuleType("monai")
    monai_data = types.ModuleType("monai.data")
    monai_data.ITKReader = object
    monai_data.load_decathlon_datalist = lambda *args, **kwargs: []
    monai_transforms = types.ModuleType("monai.transforms")
    monai_transforms.LoadImage = object
    monai.data = monai_data
    monai.transforms = monai_transforms

    stubbed = {"monai": monai, "monai.data": monai_data, "monai.transforms": monai_transforms}
    previous = {name: sys.modules.get(name) for name in stubbed}
    sys.modules.update(stubbed)
    try:
        spec = importlib.util.spec_from_file_location("image_stats_client_under_test", CLIENT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, saved in previous.items():
            if saved is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved
    return module


@pytest.fixture(scope="module")
def image_client():
    return _load_client()


def _images(dtype):
    return [np.linspace(0.0, 256.0, 4096, dtype=np.float64).reshape(64, 64).astype(dtype) for _ in range(3)]


def _histogram(module, dtype, client_name="site-A", **kwargs):
    stats = module.ImageStatistics()
    images = _images(dtype)
    stats.client_name = client_name
    stats.data_list = {"train": [{"image": index} for index in range(len(images))]}
    stats.loader = lambda index: images[index]
    stats.failure_images = 0
    return stats.histogram("train", "image", NUM_BINS, BIN_RANGE[0], BIN_RANGE[1], **kwargs)


def _edges(histogram):
    return [bucket.low_value for bucket in histogram.bins] + [histogram.bins[-1].high_value]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_image_client_reports_the_shared_grid(image_client, dtype):
    # np.histogram derives float32 edges from float32 pixels; the client asks the shared
    # helper for the edges instead, so both dtypes report the float64 grid the controller
    # derives from the same range
    edges = _edges(_histogram(image_client, dtype))

    np.testing.assert_array_equal(edges, np.linspace(*BIN_RANGE, NUM_BINS + 1))


def test_image_generator_reuses_supplied_edges_for_every_image(image_client):
    edges = np.linspace(*BIN_RANGE, NUM_BINS + 1)
    edges[1] = 1.0
    result = _histogram(image_client, np.float32, bin_edges=edges)
    expected, _ = np.histogram(np.stack(_images(np.float32)), bins=edges)
    np.testing.assert_array_equal(_edges(result), edges)
    np.testing.assert_array_equal([bucket.sample_count for bucket in result.bins], expected)


def test_invalid_grid_is_rejected_before_loading_images(image_client):
    stats = image_client.ImageStatistics()
    stats.data_list = {"train": [{"image": "unused"}]}
    stats.loader = lambda _: pytest.fail("unexpected image read")
    with pytest.raises(ValueError, match="histogram edges"):
        stats.histogram("train", "image", 2, 0, 1, bin_edges=np.array([0.0, 1.5, 1.0]))
    assert stats.failure_images == 0


@pytest.mark.parametrize("float32_first", [True, False])
def test_the_image_histograms_aggregate_in_either_order(image_client, float32_first):
    # the two sites differ only in the pixel dtype, which must not change the bins they
    # answer, so the aggregation sums their counts by position in either order
    order = [np.float32, np.float64] if float32_first else [np.float64, np.float32]
    sites = {
        f"site-{index}": {"train": {"image": _histogram(image_client, dtype)}} for index, dtype in enumerate(order)
    }
    config = {StC.STATS_HISTOGRAM: {"image": {StC.STATS_BINS: NUM_BINS, StC.STATS_BIN_RANGE: list(BIN_RANGE)}}}

    merged = get_global_stats({}, {StC.STATS_HISTOGRAM: sites}, StC.STATS_2nd_STATISTICS, config)[StC.STATS_HISTOGRAM]

    bins = merged["train"]["image"].bins
    assert len(bins) == NUM_BINS
    np.testing.assert_array_equal(_edges(merged["train"]["image"]), np.linspace(*BIN_RANGE, NUM_BINS + 1))
    for bucket, next_bucket in zip(bins, bins[1:]):
        assert bucket.high_value == next_bucket.low_value
    assert sum(bucket.sample_count for bucket in bins) == 2 * 3 * 4096
