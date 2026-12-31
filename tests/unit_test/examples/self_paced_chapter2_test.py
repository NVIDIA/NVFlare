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

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.fl_context import FLContextManager

APPLICATIONS = (
    Path(__file__).resolve().parents[3]
    / "examples/tutorials/self-paced-training/part-1_federated_learning_introduction"
    / "chapter-2_develop_federated_learning_applications"
)


def load_module(relative_path):
    spec = importlib.util.spec_from_file_location("course_example", APPLICATIONS / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lightning_model_initialization_is_reproducible_and_preserves_rng():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    model = load_module("02.2_convert_torch_lightning_to_federated_learning/code/model.py")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        first = model.LitNet().state_dict()
        torch.random.default_generator.manual_seed(42)
        before = torch.get_rng_state()
        second = model.LitNet().state_dict()
        assert torch.equal(before, torch.get_rng_state())
    assert first.keys() == second.keys()
    assert all(torch.equal(value, second[key]) for key, value in first.items())


def test_course_image_histogram_counts_each_rgb_and_grayscale_pixel_once():
    from PIL import Image

    # Exercise the actual conversion and histogram without requiring MONAI in the unit suite.
    data = Mock()
    with patch.dict("sys.modules", {"monai.data": data, "monai.transforms": Mock()}):
        stats = load_module(
            "02.1_federated_statistics/federated_statistics_with_image_data/code/client.py"
        ).ImageStatistics()
    images = {"gray": Image.new("L", (2, 2), 200), "rgb": Image.new("RGB", (2, 2), (255, 0, 0))}
    stats.data_list = {"train": [{"image": name} for name in images]}
    with patch.object(stats, "_load_data_list"):
        stats.initialize(Mock())
    stats.loader.register.assert_called_once_with(data.PILReader.return_value)
    convert = data.PILReader.call_args.kwargs["converter"]
    stats.loader.side_effect = lambda name: convert(images[name])
    histogram = stats.histogram("train", "intensity", 4, 0, 256)
    # Red has grayscale intensity 76. Counting channels would produce 12 samples for the RGB image.
    assert [b.sample_count for b in histogram.bins] == [0, 4, 0, 4]
    assert stats.failure_count("train", "intensity") == 0
    for error in (
        OSError(),
        EOFError(),
        RuntimeError("LoadImage cannot find a suitable reader"),
        ValueError("Truncated IHDR chunk"),
        Image.DecompressionBombError(),
    ):
        stats.loader.side_effect = [images["gray"], error]
        histogram = stats.histogram("train", "intensity", 4, 0, 256)
        assert stats.count("train", "intensity") == 2
        assert sum(b.sample_count for b in histogram.bins) == 4
        assert stats.failure_count("train", "intensity") == 1
    stats.loader.side_effect = TypeError("loader bug")
    with pytest.raises(TypeError, match="loader bug"):
        stats.histogram("train", "intensity", 4, 0, 256)


@pytest.mark.parametrize(
    "unreadable,read_error",
    [
        ("corrupt.png", OSError),
        ("missing.png", OSError),
        ("unreadable.unknown", RuntimeError),
        ("truncated_header.png", ValueError),
    ],
)
def test_course_image_histogram_with_real_loader(tmp_path, unreadable, read_error):
    pytest.importorskip("monai", reason="Real image-loader validation requires the image lesson's MONAI dependency")
    from PIL import Image

    Image.new("L", (2, 2), 200).save(tmp_path / "gray.png")
    Image.new("RGB", (2, 2), (255, 0, 0)).save(tmp_path / "rgb.png")
    if unreadable == "truncated_header.png":
        # Keep the PNG signature but shorten the declared IHDR length from 13 bytes to 12.
        png = (tmp_path / "gray.png").read_bytes()
        (tmp_path / unreadable).write_bytes(png[:8] + (12).to_bytes(4, "big") + png[12:])
    elif unreadable != "missing.png":
        (tmp_path / unreadable).write_bytes(b"not an image")
    manifest = [{"image": name} for name in ("gray.png", "rgb.png", unreadable)]
    (tmp_path / "site-1.json").write_text(json.dumps({"data": manifest}))
    context = FLContextManager(engine=None, identity_name="site-1", job_id="test").new_context()
    stats = load_module(
        "02.1_federated_statistics/federated_statistics_with_image_data/code/client.py"
    ).ImageStatistics(str(tmp_path))
    stats.initialize(context)

    # Verify the real loader's error, including MONAI's reader-selection wrapper.
    with pytest.raises(read_error):
        stats.loader(str(tmp_path / unreadable))
    for _ in range(2):
        histogram = stats.histogram("train", "intensity", 4, 0, 256)
        assert [b.sample_count for b in histogram.bins] == [0, 4, 0, 4]
        assert stats.count("train", "intensity") == 3
        assert stats.failure_count("train", "intensity") == 1

    records = stats.data_list["train"]
    stats.data_list["train"] = records[-1:]
    histogram = stats.histogram("train", "intensity", 4, 0, 256)
    assert [b.sample_count for b in histogram.bins] == [0, 0, 0, 0]
    assert stats.failure_count("train", "intensity") == 1

    stats.data_list["train"] = records[:2]
    histogram = stats.histogram("train", "intensity", 4, 0, 256)
    assert [b.sample_count for b in histogram.bins] == [0, 4, 0, 4]
    assert stats.failure_count("train", "intensity") == 0


def test_kmeans_only_reports_measured_homogeneity(monkeypatch, capsys):
    import numpy as np

    from nvflare.app_common.abstract.fl_model import FLModel

    client = load_module(
        "02.4_convert_machine_learning_to_federated_learning/"
        "02.4.2_convert_kmeans_to_federated_learning/code/client.py"
    )
    x = np.array([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0], [5.0, 6.0], [10.0, 10.0], [10.0, 11.0]])
    data = (x, np.array([0, 0, 1, 1, 2, 2]), len(x))
    monkeypatch.setattr(client.flare, "is_running", Mock(side_effect=[True, True, False]))
    monkeypatch.setattr(
        client.flare,
        "receive",
        Mock(
            side_effect=[
                FLModel(params={"n_clusters": 3}, current_round=0),
                FLModel(params={"center": x[[0, 2, 4]]}, current_round=1),
            ]
        ),
    )
    send = Mock()
    monkeypatch.setattr(client.flare, "send", send)
    writer = Mock()

    client.train(data, data, writer)

    initial, trained = [call.args[0] for call in send.call_args_list]
    assert initial.metrics is None
    assert initial.params["center"].shape == (3, 2)
    assert trained.metrics == {"homogeneity": 1.0}
    writer.add_scalar.assert_called_once_with("Homogeneity", 1.0, 1)
    assert "Initializing cluster centers" in capsys.readouterr().out
