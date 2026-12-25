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

"""Deterministic tests for the packaged conversion templates.

These run the shipped PyTorch, Lightning, and Hugging Face client templates
plus the custom ``ModelAggregator`` template against toy models so template rot
is caught here rather than only in expensive, nondeterministic LLM evals.
"""

import ast
import importlib.util
import inspect
import json
import shutil
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SKILLS_ROOT = REPO_ROOT / "skills"
PT_TEMPLATES = SKILLS_ROOT / "nvflare-convert-pytorch" / "assets"
LIGHTNING_TEMPLATES = SKILLS_ROOT / "nvflare-convert-lightning" / "assets"
HF_TEMPLATES = SKILLS_ROOT / "nvflare-convert-huggingface" / "assets"
HF_SCRIPTS = SKILLS_ROOT / "nvflare-convert-huggingface" / "scripts"
SHARED_TEMPLATES = SKILLS_ROOT / "nvflare-shared" / "assets"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"template_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FloatOverflow:
    def __float__(self):
        raise OverflowError("step count too large")


@pytest.mark.parametrize("link_directory", [False, True], ids=["file-symlink", "directory-symlink"])
def test_fedstats_tabular_client_rejects_csv_alias_excluded_by_inspection(tmp_path, monkeypatch, link_directory):
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext
    from nvflare.tool.agent.inspector import inspect_data

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "df_stats_client.py")
    site_1 = tmp_path / "site-1"
    site_2 = tmp_path / "site-2"
    for site in (site_1, site_2):
        site.mkdir()
        (site / "data.csv").write_text("value\n1\n", encoding="utf-8")
    try:
        if link_directory:
            (site_1 / "alias").symlink_to(site_2, target_is_directory=True)
            filename = "alias/data.csv"
        else:
            (site_1 / "alias.csv").symlink_to(site_2 / "data.csv")
            filename = "alias.csv"
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Symlink creation is unavailable: {error}")

    sites = inspect_data(tmp_path)["dataset"]["sites"]
    assert {site["name"]: site["tabular_files"] for site in sites} == {"site-1": 1, "site-2": 1}
    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    client = module.TabularStatistics(filename, str(tmp_path))

    def unexpected_read(*args, **kwargs):
        pytest.fail("CSV loading followed a symlink excluded by inspection")

    monkeypatch.setattr(module.pd, "read_csv", unexpected_read)
    with pytest.raises(ValueError, match="without symlinks"):
        client.load_data(context)


@pytest.mark.parametrize("link_root", [False, True], ids=["direct-root", "symlink-root"])
def test_fedstats_tabular_client_requires_a_regular_csv_within_the_site(tmp_path, link_root):
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "df_stats_client.py")
    root = tmp_path / "dataset"
    site = root / "site-1"
    nested = site / "nested"
    nested.mkdir(parents=True)
    (nested / "data.csv").write_text("value\n23\n", encoding="utf-8")
    (site / "directory.csv").mkdir()
    if link_root:
        mount = tmp_path / "mount"
        try:
            mount.symlink_to(root, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            pytest.skip(f"Symlink creation is unavailable: {error}")
        root = mount
    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)

    data = module.TabularStatistics("nested/data.csv", str(root)).load_data(context)
    assert data["data"]["value"].tolist() == [23]
    with pytest.raises(ValueError, match="relative to"):
        module.TabularStatistics("../site-1/nested/data.csv", str(root)).load_data(context)
    with pytest.raises(FileNotFoundError, match="regular file"):
        module.TabularStatistics("directory.csv", str(root)).load_data(context)


@pytest.mark.parametrize("link_root", [False, True], ids=["direct-root", "symlink-root"])
def test_fedstats_image_client_uses_inspected_regular_files(tmp_path, monkeypatch, link_root):
    import numpy as np

    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext
    from nvflare.tool.agent.inspector import inspect_data

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    root = tmp_path.resolve() / "dataset"
    site = root / "site-1"
    image = site / "image.png"
    nested = site / "nested" / "second.png"
    nested.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_image = outside / "outside.png"
    for path in (image, nested, outside_image):
        path.touch()
    mount = tmp_path / "mount" if link_root else root
    try:
        if link_root:
            mount.symlink_to(root, target_is_directory=True)
        (site / "alias.png").symlink_to(image)
        (site / "outside.png").symlink_to(outside_image)
        (site / "outside-dir").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Symlink creation is unavailable: {error}")

    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    client = module.ImageIntensityStatistics(str(mount))
    decoded = []

    def load_image(path):
        decoded.append(path)
        return np.array([1], dtype=np.uint8)

    monkeypatch.setattr(client, "_load_image", load_image)
    inspected = inspect_data(mount.resolve())["dataset"]["sites"][0]["image_files"]
    client.initialize(context)
    assert client.count("data", "intensity") == inspected == 2
    assert decoded == [image, nested]

    nested.unlink()
    nested.symlink_to(outside_image)
    decoded.clear()
    histogram = client.histogram("data", "intensity", 2, 0, 256)
    assert decoded == [image]
    assert [bucket.sample_count for bucket in histogram.bins] == [1, 0]
    assert client.failure_count("data", "intensity") == 1


def _write_single_tile_tiff(path, tile):
    # Pillow's regular TIFF writer emits strips. Build a single uncompressed 16-bit tile.
    from PIL import TiffImagePlugin as tiff

    pixels = tile.tobytes()
    tags = tiff.ImageFileDirectory_v2()
    tags[tiff.IMAGEWIDTH] = tags[tiff.TILEWIDTH] = tile.width
    tags[tiff.IMAGELENGTH] = tags[tiff.TILELENGTH] = tile.height
    tags[tiff.BITSPERSAMPLE] = 16
    tags[tiff.PHOTOMETRIC_INTERPRETATION] = 1
    tags[tiff.TILEBYTECOUNTS] = len(pixels)
    tags[tiff.TILEOFFSETS] = 0
    tags[tiff.TILEOFFSETS] = 8 + len(tags.tobytes())  # TIFF header followed by the image directory
    with path.open("wb") as stream:
        tags.save(stream)
        stream.write(pixels)


@pytest.mark.parametrize(
    "corruption",
    ["invalid-signature", "short-ihdr", "truncated-iccp", "oversized", "rational-strip-offset", "rational-tile-offset"],
)
def test_fedstats_corrupt_images_are_counted_once_without_logging_patient_paths(tmp_path, monkeypatch, corruption):
    image = pytest.importorskip("PIL.Image")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    site = tmp_path / "site-1"
    site.mkdir()
    tiled = corruption == "rational-tile-offset"
    mode, suffix = ("I;16", ".tiff") if corruption.endswith("-offset") else ("L", ".png")
    side = 16 if tiled else 2
    late = site / f"patient-late{suffix}"
    sample = image.new(mode, (side, side), color=90)
    if tiled:
        _write_single_tile_tiff(late, sample)
    else:
        sample.save(late)
    data = late.read_bytes()
    (site / f"patient-readable{suffix}").write_bytes(data)
    corrupt = b"invalid"
    if corruption == "short-ihdr":
        # Pillow raises ValueError if the PNG header declares fewer than 13 bytes.
        corrupt = bytearray(data)
        corrupt[11] = 12
    elif corruption == "truncated-iccp":
        from io import BytesIO

        from PIL import PngImagePlugin

        # Omit the compression byte after the profile name. Place the chunk after IDAT so load() parses it.
        chunk = BytesIO()
        PngImagePlugin.putchunk(chunk, b"iCCP", b"profile\x00")
        assert data[-8:-4] == b"IEND"
        corrupt = data[:-12] + chunk.getvalue() + data[-12:]
    elif corruption == "oversized":
        # Trigger Pillow's hard limit (> twice MAX_IMAGE_PIXELS) with a tiny, valid PNG.
        monkeypatch.setattr(image, "MAX_IMAGE_PIXELS", side * side)
        oversized = tmp_path / "oversized.png"
        image.new("L", (3, 3)).save(oversized)
        with pytest.raises(image.DecompressionBombError):
            image.open(oversized)
        corrupt = oversized.read_bytes()
    elif suffix == ".tiff":
        from PIL import TiffImagePlugin

        # Change the little-endian offset tag from LONG to RATIONAL.
        tag = TiffImagePlugin.TILEOFFSETS if tiled else TiffImagePlugin.STRIPOFFSETS
        key = tag.to_bytes(2, "little")
        corrupt = data.replace(key + b"\x04\x00", key + b"\x05\x00", 1)
        assert corrupt != data
    (site / f"patient-initial{suffix}").write_bytes(corrupt)
    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value=site.name, private=False, sticky=False)
    client = module.ImageIntensityStatistics(str(tmp_path))
    messages = []
    monkeypatch.setattr(client, "log_warning", lambda ctx, msg, **kwargs: messages.append(msg))
    client.initialize(context)
    assert client.failure_count("data", "intensity") == 1
    late.write_bytes(corrupt)
    for _ in range(2):
        histogram = client.histogram("data", "intensity", 2, 0, 256)
        assert [bucket.sample_count for bucket in histogram.bins] == [side * side, 0]
        assert client.failure_count("data", "intensity") == 2
    assert len(messages) == 1
    assert "patient" not in messages[0] and str(site.resolve()) not in messages[0]


@pytest.mark.parametrize(("suffix", "error"), [(".tiff", TypeError), (".png", IndexError)])
def test_fedstats_image_valid_file_propagates_unexpected_decoder_error(tmp_path, monkeypatch, suffix, error):
    image = pytest.importorskip("PIL.Image")

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    path = tmp_path / f"valid{suffix}"
    image.new("I;16", (2, 2), color=90).save(path)

    def broken_decode(self):
        raise error("decoder bug")

    with image.open(path) as valid:
        monkeypatch.setattr(type(valid), "load", broken_decode)
    with pytest.raises(error, match="decoder bug"):
        module.ImageIntensityStatistics._load_image(path)


@pytest.mark.parametrize("phase", ["initialize", "decode", "histogram"])
def test_fedstats_image_errors_do_not_masquerade_as_corruption(tmp_path, monkeypatch, phase):
    import numpy as np

    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    site = tmp_path / "site-1"
    site.mkdir()
    (site / "image.png").touch()
    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value=site.name, private=False, sticky=False)
    client = module.ImageIntensityStatistics(str(tmp_path))

    def broken_loader(path):
        raise RuntimeError("loader bug")

    def broken_histogram(arr, bins):
        raise OSError("histogram backend failed")

    if phase == "initialize":
        monkeypatch.setattr(client, "_load_image", broken_loader)
        with pytest.raises(RuntimeError, match="loader bug"):
            client.initialize(context)
    else:
        monkeypatch.setattr(client, "_load_image", lambda path: np.array([10]))
        client.initialize(context)
        if phase == "decode":
            monkeypatch.setattr(client, "_load_image", broken_loader)
        else:
            monkeypatch.setattr(np, "histogram", broken_histogram)
        with pytest.raises(RuntimeError if phase == "decode" else OSError):
            client.histogram("data", "intensity", 2, 0, 256)
    assert client.failure_count("data", "intensity") == 0


@pytest.mark.parametrize(
    ("dtype", "extension", "values", "value_range"),
    [
        ("bool", ".png", [0, 0, 1, 1], (0, 2)),
        ("bool", ".tiff", [0, 0, 1, 1], (0, 2)),
        ("uint8", ".png", [0, 127, 128, 255], (0, 256)),
        ("uint16", ".png", [0, 32767, 32768, 65535], (0, 65536)),
        ("uint16", ".tiff", [0, 32767, 32768, 65535], (0, 65536)),
        ("int32", ".tiff", [-1000, -1, 0, 1000], (-1024, 1024)),
        ("float32", ".tiff", [0.0, 0.25, 0.5, 0.75], (0, 1)),
    ],
)
def test_fedstats_image_histogram_preserves_scalar_intensities(tmp_path, dtype, extension, values, value_range):
    import numpy as np

    image = pytest.importorskip("PIL.Image")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    root = tmp_path.resolve()
    site = root / "site-1"
    site.mkdir()
    path = site / f"image{extension}"
    pixels = np.array(values, dtype=dtype).reshape(2, 2)
    image.fromarray(pixels).save(path)
    if dtype == "bool":
        with image.open(path) as stored:
            assert stored.mode == "1"
    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    client = module.ImageIntensityStatistics(str(root))

    client.initialize(context)
    np.testing.assert_array_equal(client._read_image(path), pixels)
    histogram = client.histogram("data", "intensity", 2, *value_range)

    assert client.count("data", "intensity") == 1
    assert client.failure_count("data", "intensity") == 0
    assert [bucket.sample_count for bucket in histogram.bins] == [2, 2]
    assert [(bucket.low_value, bucket.high_value) for bucket in histogram.bins] == [
        (value_range[0], sum(value_range) / 2),
        (sum(value_range) / 2, value_range[1]),
    ]


def test_fedstats_image_template_counts_on_supplied_edges(tmp_path, monkeypatch):
    import numpy as np

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    client = module.ImageIntensityStatistics(str(tmp_path))
    client.image_paths = [tmp_path / "one.tiff", tmp_path / "two.tiff"]
    monkeypatch.setattr(client, "_read_image", lambda _: np.array([1, 4, 10], dtype=np.float32))
    edges = np.array([0.0, 2.0, 10.0])
    result = client.histogram("data", "intensity", 2, 0, 10, bin_edges=edges)
    assert [tuple(bucket) for bucket in result.bins] == [(0, 2, 2), (2, 10, 4)]


def test_fedstats_image_histogram_aggregates_mixed_site_dtypes(tmp_path):
    import numpy as np

    image = pytest.importorskip("PIL.Image")
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_common.statistics.numeric_stats import accumulate_hists

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    global_hists = {}
    for site_name, dtype in (("site-1", np.uint16), ("site-2", np.float32)):
        site = tmp_path / site_name
        site.mkdir()
        image.fromarray(np.full((1, 206), 2500, dtype=dtype)).save(site / "pixels.tiff")
        context = FLContext()
        context.put(key=ReservedKey.IDENTITY_NAME, value=site_name, private=False, sticky=False)
        client = module.ImageIntensityStatistics(str(tmp_path))
        client.initialize(context)

        # The bin containing 2500 starts at 2457.6, which rounds differently in float32.
        histogram = client.histogram("data", "intensity", 20, 0, 4096)
        assert client.failure_count("data", "intensity") == 0
        assert histogram.bins[12].sample_count == 206
        global_hists = accumulate_hists({"data": {"intensity": histogram}}, global_hists)

    assert [bucket.sample_count for bucket in global_hists["data"]["intensity"].bins] == [0] * 12 + [412] + [0] * 7


def test_fedstats_color_images_still_use_8bit_grayscale(tmp_path):
    import numpy as np

    image = pytest.importorskip("PIL.Image")
    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    path = tmp_path / "color.png"
    pixels = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    image.fromarray(pixels).save(path)

    decoded = module.ImageIntensityStatistics._load_image(path)

    assert decoded.dtype == np.uint8
    np.testing.assert_array_equal(decoded, [[76, 150], [29, 255]])


def test_fedstats_image_client_rejects_incomplete_site_traversal(tmp_path, monkeypatch):
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext

    module = _load_module(SKILLS_ROOT / "nvflare-fed-stats" / "assets" / "image_stats_client.py")
    root = tmp_path.resolve()
    site = root / "site-1"
    unreadable = site / "nested"
    unreadable.mkdir(parents=True)
    (site / "first.png").touch()
    (unreadable / "second.png").touch()
    scandir = module.os.scandir

    def scan_directory(path):
        if path in (unreadable, str(unreadable)):
            raise PermissionError("Cannot enumerate nested image directory")
        return scandir(path)

    context = FLContext()
    context.put(key=ReservedKey.IDENTITY_NAME, value="site-1", private=False, sticky=False)
    client = module.ImageIntensityStatistics(str(root))
    decoded = []
    monkeypatch.setattr(client, "_read_image", decoded.append)
    monkeypatch.setattr(module.os, "scandir", scan_directory)

    with pytest.raises(PermissionError, match="Cannot enumerate nested image directory"):
        client.initialize(context)
    assert client.image_paths is None
    assert not decoded


def test_huggingface_model_resolver_returns_existing_local_path(tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    result = module.resolve_model_snapshot(str(model_dir), source="local")

    assert result == {
        "download_authorized": False,
        "identifier": str(model_dir),
        "resolved_path": str(model_dir.resolve()),
        "source": "local",
        "status": "available",
    }


def test_huggingface_model_resolver_loads_exception_from_legacy_public_utils(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    hub_module = types.ModuleType("huggingface_hub")
    hub_module.__path__ = []
    utils_module = types.ModuleType("huggingface_hub.utils")

    class _LegacyLocalEntryNotFoundError(Exception):
        pass

    def snapshot_download(**_kwargs):
        return "/cached/snapshot"

    hub_module.snapshot_download = snapshot_download
    utils_module.LocalEntryNotFoundError = _LegacyLocalEntryNotFoundError
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils_module)
    monkeypatch.delitem(sys.modules, "huggingface_hub.errors", raising=False)

    loaded_download, loaded_error = module._load_huggingface_hub()

    assert loaded_download is snapshot_download
    assert loaded_error is _LegacyLocalEntryNotFoundError


def test_huggingface_model_resolver_does_not_treat_missing_bare_local_path_as_hub(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    def unexpected_hub_load():
        raise AssertionError("an explicit local path must not load huggingface_hub")

    monkeypatch.setattr(module, "_load_huggingface_hub", unexpected_hub_load)

    result = module.resolve_model_snapshot("models/checkpoint", source="local", source_root=str(tmp_path))

    assert result == {
        "download_authorized": False,
        "identifier": "models/checkpoint",
        "reason": "local_path_not_found",
        "resolved_path": None,
        "source": "local",
        "status": "missing",
    }


def test_huggingface_model_resolver_resolves_relative_local_path_from_source_root(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    source_root = tmp_path / "source"
    model_dir = source_root / "models" / "checkpoint"
    model_dir.mkdir(parents=True)
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)

    assert (
        module.main(
            [
                "--source",
                "local",
                "--source-root",
                str(source_root),
                "models/checkpoint",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)

    assert result["resolved_path"] == str(model_dir.resolve())
    assert result["source"] == "local"


def test_huggingface_model_resolver_rejects_relative_local_path_without_absolute_source_root(tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    with pytest.raises(ValueError, match="relative local identifiers require an absolute source_root"):
        module.resolve_model_snapshot("models/checkpoint", source="local")
    with pytest.raises(ValueError, match="source_root must be an absolute path"):
        module.resolve_model_snapshot("models/checkpoint", source="local", source_root="source")


def test_huggingface_model_resolver_rejects_source_root_with_absolute_local_path(tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    source_root = tmp_path / "source"
    model_dir = source_root / "models" / "checkpoint"
    model_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="source_root can only be used with a relative local identifier"):
        module.resolve_model_snapshot(str(model_dir), source="local", source_root=str(source_root))


def test_huggingface_model_resolver_does_not_treat_existing_hub_id_as_local(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    local_collision = tmp_path / "org" / "model"
    local_collision.mkdir(parents=True)
    hub_snapshot = tmp_path / "hub-snapshot"
    hub_snapshot.mkdir()
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(hub_snapshot)

    class _CacheMiss(Exception):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    result = module.resolve_model_snapshot("org/model", source="hub")

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": True,
            "token": False,
            "repo_id": "org/model",
            "revision": None,
        }
    ]
    assert result["resolved_path"] == str(hub_snapshot.resolve())
    assert result["repo_type"] == "model"
    assert result["source"] == "hub_cache"


def test_huggingface_model_resolver_reports_cache_miss_without_failing(monkeypatch, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        raise _CacheMiss("not cached")

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    assert module.main(["--source", "hub", "org/model"]) == 0
    result = json.loads(capsys.readouterr().out)

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": True,
            "token": False,
            "repo_id": "org/model",
            "revision": None,
        }
    ]
    assert result == {
        "download_authorized": False,
        "identifier": "org/model",
        "reason": "not_cached",
        "repo_type": "model",
        "resolved_path": None,
        "revision": None,
        "source": "hub_cache",
        "status": "missing",
    }


@pytest.mark.parametrize(
    "hub_offline,transformers_offline,revision",
    [("0", "1", None), ("1", "0", "a" * 40)],
    ids=["transformers-offline-metadata", "hub-offline-pinned"],
)
def test_huggingface_model_resolver_blocks_download_when_offline(
    monkeypatch, hub_offline, transformers_offline, revision
):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", hub_offline)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", transformers_offline)

    def unexpected_hub_call(*args, **kwargs):
        pytest.fail("Offline mode must block before Hub metadata lookup or snapshot loading")

    monkeypatch.setattr(module, "_resolve_hub_revision", unexpected_hub_call)
    monkeypatch.setattr(module, "_load_huggingface_hub", unexpected_hub_call)

    with pytest.raises(ValueError, match="blocked by Hugging Face offline mode"):
        module.resolve_model_snapshot("org/model", source="hub", allow_download=True, revision=revision)


@pytest.mark.parametrize("approved,other", [("model", "dataset"), ("dataset", "model")])
def test_huggingface_resolver_scopes_network_opt_in_to_one_artifact(monkeypatch, tmp_path, capsys, approved, other):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    revision = "a" * 40
    lookups = []
    snapshots = []

    def resolve_revision(identifier, repo_type):
        lookups.append((identifier, repo_type))
        return revision

    def snapshot_download(*, repo_id, repo_type="model", revision, local_files_only, token, cache_dir):
        snapshots.append((repo_id, repo_type, revision, local_files_only, token))
        if local_files_only:
            raise FileNotFoundError("not cached")
        return str(tmp_path)

    monkeypatch.setattr(module, "_resolve_hub_revision", resolve_revision)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, FileNotFoundError))
    # A model and dataset can share a Hub ID. Only the first invocation opts in.
    args = ["--source", "hub", "org/shared", "--repo-type"]
    assert module.main([*args, approved, "--allow-download"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["download_authorized"] is True
    assert result["identifier"] == "org/shared"
    assert result["repo_type"] == approved
    assert result["revision"] == revision

    assert module.main([*args, other]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["download_authorized"] is False
    assert result["repo_type"] == other
    assert result["status"] == "missing"
    assert lookups == [("org/shared", approved)]
    assert snapshots == [("org/shared", approved, revision, False, False), ("org/shared", other, None, True, False)]


def test_huggingface_model_resolver_downloads_once_only_when_authorized(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    revision = "a" * 40
    snapshot_dir = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot_dir.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot_dir)

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    result = module.resolve_model_snapshot(
        "org/model",
        source="hub",
        allow_download=True,
        revision=revision,
        cache_dir=str(tmp_path),
    )

    assert calls == [
        {
            "cache_dir": str(tmp_path),
            "local_files_only": False,
            "token": False,
            "repo_id": "org/model",
            "revision": revision,
        }
    ]
    assert result == {
        "download_authorized": True,
        "identifier": "org/model",
        "resolved_path": str(snapshot_dir.resolve()),
        "repo_type": "model",
        "revision": revision,
        "source": "hub_download_or_cache",
        "status": "available",
    }


def test_huggingface_model_resolver_resolves_revision_for_authorized_download(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    revision = "b" * 40
    snapshot_dir = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot_dir.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot_dir)

    monkeypatch.setattr(module, "_resolve_hub_revision", lambda identifier, repo_type: revision)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    result = module.resolve_model_snapshot("org/model", source="hub", allow_download=True)

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": False,
            "token": False,
            "repo_id": "org/model",
            "revision": revision,
        }
    ]
    assert result["revision"] == revision
    assert result["resolved_path"] == str(snapshot_dir.resolve())


def test_huggingface_model_resolver_uses_public_api_for_revision_lookup(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "c" * 40
    hub_module = types.ModuleType("huggingface_hub")

    class _HfApi:
        def model_info(self, *, repo_id, token):
            assert repo_id == "org/model"
            assert token is False
            return types.SimpleNamespace(sha=revision)

    hub_module.HfApi = _HfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)

    assert module._resolve_hub_revision("org/model", "model") == revision


def test_huggingface_model_resolver_uses_dataset_repo_type_for_cache_only_lookup(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    dataset_snapshot = tmp_path / "datasets--org--data" / "snapshots" / ("d" * 40)
    dataset_snapshot.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(dataset_snapshot)

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    assert module.main(["--source", "hub", "--repo-type", "dataset", "org/data"]) == 0
    result = json.loads(capsys.readouterr().out)

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": True,
            "token": False,
            "repo_id": "org/data",
            "repo_type": "dataset",
            "revision": None,
        }
    ]
    assert result["repo_type"] == "dataset"
    assert result["resolved_path"] == str(dataset_snapshot.resolve())


def test_huggingface_model_resolver_uses_dataset_api_for_revision_lookup(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    revision = "e" * 40
    hub_module = types.ModuleType("huggingface_hub")

    class _HfApi:
        def dataset_info(self, *, repo_id, token):
            assert repo_id == "org/data"
            assert token is False
            return types.SimpleNamespace(sha=revision)

    hub_module.HfApi = _HfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)

    assert module._resolve_hub_revision("org/data", "dataset") == revision


def test_huggingface_model_resolver_downloads_pinned_dataset_only_when_authorized(monkeypatch, tmp_path):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    revision = "f" * 40
    dataset_snapshot = tmp_path / "datasets--org--data" / "snapshots" / revision
    dataset_snapshot.mkdir(parents=True)
    calls = []

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(dataset_snapshot)

    def resolve_revision(identifier, repo_type):
        assert (identifier, repo_type) == ("org/data", "dataset")
        return revision

    monkeypatch.setattr(module, "_resolve_hub_revision", resolve_revision)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    result = module.resolve_model_snapshot(
        "org/data",
        source="hub",
        repo_type="dataset",
        allow_download=True,
    )

    assert calls == [
        {
            "cache_dir": None,
            "local_files_only": False,
            "token": False,
            "repo_id": "org/data",
            "repo_type": "dataset",
            "revision": revision,
        }
    ]
    assert result["download_authorized"] is True
    assert result["repo_type"] == "dataset"
    assert result["revision"] == revision


@pytest.mark.parametrize("revision", ["main", "abc123", "g" * 40])
def test_huggingface_model_resolver_requires_immutable_revision_for_download(monkeypatch, revision):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")

    def unexpected_hub_load():
        raise AssertionError("an invalid revision must fail before loading huggingface_hub")

    monkeypatch.setattr(module, "_load_huggingface_hub", unexpected_hub_load)

    with pytest.raises(ValueError, match="40-character commit SHA"):
        module.resolve_model_snapshot("org/model", source="hub", allow_download=True, revision=revision)


@pytest.mark.parametrize("repo_type,revision", [("model", "main"), ("dataset", None)])
def test_huggingface_model_resolver_rejects_unpinned_hub_metadata(monkeypatch, repo_type, revision):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")

    def metadata(*, repo_id, token):
        assert repo_id == "org/artifact" and token is False
        return types.SimpleNamespace(sha=revision)

    def unexpected_download(**kwargs):
        pytest.fail("An invalid Hub revision must stop resolution before snapshot_download")

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = lambda: types.SimpleNamespace(**{f"{repo_type}_info": metadata})
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (unexpected_download, FileNotFoundError))
    with pytest.raises(ValueError, match="40-character commit SHA"):
        module.main(["--source", "hub", "--repo-type", repo_type, "--allow-download", "org/artifact"])


def test_huggingface_model_resolver_does_not_hide_authorized_download_failure(monkeypatch):
    module = _load_module(HF_SCRIPTS / "resolve_model_snapshot.py")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")

    class _CacheMiss(Exception):
        pass

    def snapshot_download(**_kwargs):
        raise _CacheMiss("authorized resolution failed")

    monkeypatch.setattr(module, "_load_huggingface_hub", lambda: (snapshot_download, _CacheMiss))

    with pytest.raises(_CacheMiss, match="authorized resolution failed"):
        module.resolve_model_snapshot("org/model", source="hub", allow_download=True, revision="a" * 40)


def test_non_fedavg_tensor_profile_omits_unsupported_disk_offload(tmp_path):
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe
    from nvflare.client.config import ExchangeFormat

    train_script = tmp_path / "client.py"
    train_script.write_text("pass\n", encoding="utf-8")
    parameters = inspect.signature(CyclicRecipe).parameters

    assert "server_expected_format" in parameters
    assert "enable_tensor_disk_offload" not in parameters

    recipe = CyclicRecipe(
        name="skill-capability-test",
        model={"class_path": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 1}},
        train_script=str(train_script),
        min_clients=2,
        server_expected_format=ExchangeFormat.PYTORCH,
    )
    recipe.add_decomposers(["nvflare.app_opt.pt.decomposers.TensorDecomposer"])

    assert recipe.server_expected_format == ExchangeFormat.PYTORCH


def test_cyclic_parameterized_model_config_exports_normalized_path(tmp_path):
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe

    train_script = tmp_path / "client.py"
    train_script.write_text("pass\n", encoding="utf-8")
    recipe = CyclicRecipe(
        name="skill-cyclic-model-config-test",
        model={"class_path": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 1}},
        train_script=str(train_script),
        min_clients=2,
    )

    export_root = tmp_path / "export"
    recipe.export(str(export_root))
    server_config = json.loads(
        (export_root / recipe.name / "app" / "config" / "config_fed_server.json").read_text(encoding="utf-8")
    )
    persistor = next((component for component in server_config["components"] if component["id"] == "persistor"), None)

    assert persistor is not None, f"persistor missing from server components: {server_config['components']!r}"
    assert persistor["args"]["model"] == {
        "path": "torch.nn.Linear",
        "args": {"in_features": 2, "out_features": 1},
    }


@pytest.mark.parametrize("recipe_name", ["fedavg-pt", "swarm-pt"])
@pytest.mark.parametrize("selection_enabled", [False, True])
def test_recipe_selection_contract_uses_documented_disable_value_and_owner(tmp_path, recipe_name, selection_enabled):
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
    from nvflare.app_opt.pt.recipes.swarm import SwarmLearningRecipe

    train_script = tmp_path / "client.py"
    train_script.write_text("pass\n", encoding="utf-8")
    swarm = recipe_name == "swarm-pt"
    recipe_class = SwarmLearningRecipe if swarm else FedAvgRecipe
    recipe = recipe_class(
        name="selection-contract",
        model={"class_path": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 1}},
        train_script=str(train_script),
        min_clients=2,
        num_rounds=1,
        key_metric="val_loss" if selection_enabled else (None if swarm else ""),
        key_metric_mode="min",
    )
    export_root = tmp_path / "export"
    recipe.export(str(export_root))

    def selectors(value):
        found = []
        if isinstance(value, dict):
            if str(value.get("path", "")).endswith(".IntimeModelSelector"):
                found.append(value)
            for child in value.values():
                found.extend(selectors(child))
        elif isinstance(value, list):
            for child in value:
                found.extend(selectors(child))
        return found

    config_paths = list((export_root / recipe.name).rglob("config_fed_*.json"))
    assert any(path.name == "config_fed_client.json" for path in config_paths)
    assert any(path.name == "config_fed_server.json" for path in config_paths)
    owner_config = "config_fed_client.json" if swarm else "config_fed_server.json"
    selector_configs = []
    for path in config_paths:
        configured = selectors(json.loads(path.read_text(encoding="utf-8")))
        if configured:
            selector_configs.append(path.name)
            assert all(selector["args"]["key_metric"] == "val_loss" for selector in configured)
            assert all(selector["args"]["negate_key_metric"] is True for selector in configured)
    if selection_enabled:
        assert selector_configs
        assert set(selector_configs) == {owner_config}
    else:
        assert selector_configs == []


def test_pytorch_eval_template_computes_metric_against_toy_model():
    torch = pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    model = torch.nn.Linear(4, 2)
    features = torch.randn(6, 4)
    labels = torch.randint(0, 2, (6,))
    val_loader = [(features, labels)]

    metric = module.evaluate(model, val_loader, device="cpu")

    assert isinstance(metric, float)
    assert 0.0 <= metric <= 1.0


def test_pytorch_eval_template_restores_training_mode():
    # evaluate() must not leave the model in eval mode, or a later training round
    # would run with dropout/batchnorm disabled.
    torch = pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    model = torch.nn.Linear(4, 2)
    model.train()
    features = torch.randn(4, 4)
    labels = torch.randint(0, 2, (4,))

    module.evaluate(model, [(features, labels)], device="cpu")

    assert model.training is True


def test_pytorch_eval_template_fails_closed_on_empty_data():
    pytest.importorskip("torch")
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    with pytest.raises(RuntimeError):
        module.evaluate(_DummyModel(), [], device="cpu")


def test_pytorch_eval_template_initializes_flare_before_training_setup():
    source = (PT_TEMPLATES / "client_with_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main_func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")

    init_line = None
    setup_line = None
    loop_line = None
    for node in ast.walk(main_func):
        if isinstance(node, ast.While):
            loop_line = node.lineno
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "flare"
            and node.func.attr == "init"
        ):
            init_line = node.lineno
        if isinstance(node.func, ast.Name) and node.func.id == "train_setup_factory":
            setup_line = node.lineno

    assert init_line is not None
    assert setup_line is not None
    assert loop_line is not None
    assert init_line < setup_line < loop_line


def test_pytorch_model_factory_can_use_initialized_site_context(monkeypatch):
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")
    events = []

    def site_name():
        assert events == ["init"], "model factory used Client API context before initialization"
        return "site-1"

    class Model:
        def __init__(self):
            events.append(module.flare.get_site_name())

        def to(self, device):
            events.append(f"device:{device}")

    def training_setup(model, device):
        assert isinstance(model, Model)
        assert device == "cpu"
        events.append("training-setup")

    monkeypatch.setattr(module.flare, "init", lambda: events.append("init"))
    monkeypatch.setattr(module.flare, "get_site_name", site_name)
    monkeypatch.setattr(module.flare, "is_running", lambda: False)

    module.main(Model, training_setup, lambda *_: pytest.fail("no round was started"), val_loader=())

    assert events == ["init", "site-1", "device:cpu", "training-setup"]


def test_pytorch_eval_template_sends_completed_round_steps_for_fedavg(monkeypatch):
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")
    sent_models = []

    class _Tensor:
        def detach(self):
            return self

        def cpu(self):
            return self

    class _Model:
        def to(self, device):
            return self

        def load_state_dict(self, params):
            assert params == {"weight": "global"}

        def state_dict(self):
            return {"weight": _Tensor()}

    running = iter((True, False))
    monkeypatch.setattr(module.flare, "init", lambda: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: next(running))
    monkeypatch.setattr(module.flare, "receive", lambda: types.SimpleNamespace(params={"weight": "global"}))
    monkeypatch.setattr(module.flare, "is_evaluate", lambda: False)
    monkeypatch.setattr(module.flare, "send", sent_models.append)
    monkeypatch.setattr(module, "evaluate", lambda *args, **kwargs: 0.75)

    module.main(
        model_factory=_Model,
        train_setup_factory=lambda model, device: object(),
        train_one_round=lambda model, train_state: 7,
        val_loader=(),
    )

    assert len(sent_models) == 1
    assert sent_models[0].meta[module.MetaKey.NUM_STEPS_CURRENT_ROUND] == 7


@pytest.mark.parametrize("invalid_steps", [None, 0, -1, 1.5, float("inf"), True, "not-a-number"])
def test_pytorch_eval_template_rejects_missing_or_invalid_round_steps(monkeypatch, invalid_steps):
    module = _load_module(PT_TEMPLATES / "client_with_eval.py")

    class _Model:
        def to(self, device):
            return self

        def load_state_dict(self, params):
            pass

    monkeypatch.setattr(module.flare, "init", lambda: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: True)
    monkeypatch.setattr(module.flare, "receive", lambda: types.SimpleNamespace(params={}))
    monkeypatch.setattr(module.flare, "is_evaluate", lambda: False)
    monkeypatch.setattr(module, "evaluate", lambda *args, **kwargs: 0.75)

    with pytest.raises(RuntimeError, match="completed optimizer steps"):
        module.main(
            model_factory=_Model,
            train_setup_factory=lambda model, device: object(),
            train_one_round=lambda model, train_state: invalid_steps,
            val_loader=(),
        )


@pytest.mark.parametrize(
    "evaluate_before_train, expected_events",
    [
        (True, ["init", "factory", "patch", "is_running", "evaluate", "train", "is_running"]),
        (False, ["init", "factory", "patch", "is_running", "train", "is_running"]),
    ],
)
def test_huggingface_client_template_preserves_trainer_sequence(monkeypatch, evaluate_before_train, expected_events):
    module = _load_module(HF_TEMPLATES / "client_with_eval.py")
    events = []

    class _Trainer:
        def evaluate(self):
            events.append("evaluate")

        def train(self):
            events.append("train")

    def trainer_factory():
        events.append("factory")
        return _Trainer()

    running = iter((True, False))
    monkeypatch.setattr(module.flare, "init", lambda: events.append("init"))
    monkeypatch.setattr(module.flare, "patch", lambda trainer: events.append("patch"))
    monkeypatch.setattr(
        module.flare,
        "is_running",
        lambda: events.append("is_running") or next(running),
    )

    module.main(trainer_factory, evaluate_before_train=evaluate_before_train)

    assert events == expected_events


def test_huggingface_client_template_delegates_rank_resolution_to_product_init(monkeypatch):
    module = _load_module(HF_TEMPLATES / "client_with_eval.py")
    observed = []

    monkeypatch.setattr(module.flare, "init", lambda: observed.append("init"))
    monkeypatch.setattr(module.flare, "patch", lambda trainer: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: False)

    assert "rank" not in inspect.signature(module.main).parameters
    module.main(lambda: object())
    assert observed == ["init"]


def test_huggingface_job_template_uses_private_persistent_implicit_simulation_workspace(tmp_path):
    module = _load_module(HF_TEMPLATES / "job.py")

    implicit_workspace = module._simulation_workspace(None)
    assert implicit_workspace.is_dir()

    # The template prints a result path under this directory after the simulation
    # finishes, so the default workspace must survive long enough to inspect it.
    assert implicit_workspace.exists()
    shutil.rmtree(implicit_workspace)

    explicit_workspace = tmp_path / "workspace"
    explicit_workspace.mkdir()
    assert module._simulation_workspace(explicit_workspace) == explicit_workspace

    assert explicit_workspace.is_dir()


def test_huggingface_job_template_advertises_simulation_workspace(monkeypatch, tmp_path, capsys):
    module = _load_module(HF_TEMPLATES / "job.py")
    executed_workspaces = []
    status_workspaces = []
    result_workspaces = []

    class _Run:
        def __init__(self, workspace_root):
            self.workspace_root = workspace_root

        def get_status(self):
            status_workspaces.append(self.workspace_root)
            return "FINISHED"

        def get_result(self):
            result_workspaces.append(self.workspace_root)
            return str(self.workspace_root / "result")

    class _Recipe:
        def execute(self, sim_env):
            workspace_root = Path(sim_env.workspace_root)
            assert workspace_root.is_dir()
            executed_workspaces.append(workspace_root)
            return _Run(workspace_root)

    monkeypatch.setattr(module, "build_recipe", lambda **kwargs: _Recipe())
    monkeypatch.setattr(module, "SimEnv", lambda **kwargs: types.SimpleNamespace(**kwargs))

    required_args = ["job.py", "--model_name_or_path", "model"]
    monkeypatch.setattr(sys, "argv", required_args)
    module.main()
    implicit_output = capsys.readouterr().out

    assert "Job Status is: FINISHED" in implicit_output
    assert f"Result can be found in: {executed_workspaces[-1] / 'result'}" in implicit_output
    assert status_workspaces == [executed_workspaces[-1]]
    assert result_workspaces == [executed_workspaces[-1]]
    assert executed_workspaces[-1].exists()
    shutil.rmtree(executed_workspaces[-1])

    explicit_workspace = tmp_path / "workspace"
    explicit_workspace.mkdir()
    monkeypatch.setattr(sys, "argv", [*required_args, "--workspace_root", str(explicit_workspace)])
    module.main()
    explicit_output = capsys.readouterr().out

    assert "Job Status is: FINISHED" in explicit_output
    assert f"Result can be found in: {explicit_workspace / 'result'}" in explicit_output
    assert status_workspaces == [executed_workspaces[0], explicit_workspace]
    assert result_workspaces == [executed_workspaces[0], explicit_workspace]
    assert explicit_workspace.is_dir()


def test_huggingface_job_template_resolves_only_source_local_paths_from_another_cwd(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    source_root = tmp_path / "read-only-source"
    relative_data = source_root / "datasets" / "sst2"
    relative_data.mkdir(parents=True)
    absolute_data = tmp_path / "absolute-data"
    absolute_data.mkdir()

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)

    assert module.resolve_source_local_path("datasets/sst2", source_root=source_root) == relative_data.resolve()
    assert module.resolve_source_local_path(absolute_data, source_root=source_root) == absolute_data.resolve()
    assert module.resolve_source_local_path("datasets/sst2", source_root=module.SOURCE_DIR) != relative_data.resolve()
    assert Path.cwd() == caller_dir


def test_huggingface_job_template_rejects_relative_source_root():
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="source_root must be an absolute path"):
        module.resolve_source_local_path("datasets/sst2", source_root="source")


def test_huggingface_job_template_does_not_assume_a_source_data_argument(monkeypatch):
    module = _load_module(HF_TEMPLATES / "job.py")
    source = (HF_TEMPLATES / "job.py").read_text(encoding="utf-8")

    def fail_if_called(_value):
        raise AssertionError("Hub identifiers must not be passed through the local-path resolver")

    monkeypatch.setattr(module, "resolve_source_local_path", fail_if_called)
    train_args = module.build_train_args("org/model", 2)

    assert "--model_name_or_path org/model" in train_args
    assert "data_root" not in inspect.signature(module.build_train_args).parameters
    assert "data_root" not in inspect.signature(module.build_recipe).parameters
    assert 'parser.add_argument("--data_root"' not in source


def test_huggingface_client_template_has_one_patch_and_no_manual_exchange():
    source = (HF_TEMPLATES / "client_with_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "flare"
    ]

    assert [node.func.attr for node in calls].count("patch") == 1
    assert not {node.func.attr for node in calls} & {"receive", "send"}


def test_huggingface_server_model_template_preserves_deterministic_source_state(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    def load_model(model_name_or_path, **kwargs):
        calls.append((model_name_or_path, dict(kwargs)))
        torch.manual_seed(kwargs["seed"])
        return torch.nn.Linear(kwargs["in_features"], kwargs["out_features"])

    source_model_module = types.ModuleType("model")
    source_model_module.load_model = load_model
    monkeypatch.setitem(sys.modules, "model", source_model_module)

    module = _load_module(HF_TEMPLATES / "server_model.py")
    constructor_args = {"in_features": 4, "out_features": 2, "seed": 17}
    source_model = load_model("local-model", **constructor_args)
    server_model = module.ServerModel("local-model", **constructor_args)
    source_state = source_model.state_dict()
    server_state = server_model.state_dict()

    assert calls == [("local-model", constructor_args), ("local-model", constructor_args)]
    assert source_state.keys() == server_state.keys()
    assert all(source_state[key].shape == server_state[key].shape for key in source_state)
    assert all(source_state[key].dtype == server_state[key].dtype for key in source_state)
    assert all(torch.equal(source_state[key], server_state[key]) for key in source_state)


def test_huggingface_job_template_uses_pytorch_fast_path_and_packages_model_files(monkeypatch):
    module = _load_module(HF_TEMPLATES / "job.py")

    class _Recipe:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.server_files = []
            self.client_files = []

        def add_server_file(self, path):
            self.server_files.append(path)

        def add_client_file(self, path):
            self.client_files.append(path)

    monkeypatch.setattr(module, "FedAvgRecipe", _Recipe)
    recipe = module.build_recipe(
        name="hf-test",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=3,
        key_metric="eval_accuracy",
    )

    assert recipe.kwargs["model"] == {
        "class_path": "server_model.ServerModel",
        "args": {"model_name_or_path": "local-model"},
    }
    assert recipe.kwargs["train_script"] == "client.py"
    assert recipe.kwargs["min_clients"] == 2
    assert recipe.kwargs["num_rounds"] == 3
    assert recipe.kwargs["key_metric"] == "eval_accuracy"
    assert [Path(path).name for path in recipe.server_files] == ["server_model.py", "model.py"]
    assert [Path(path).name for path in recipe.client_files] == ["client.py", "model.py"]
    assert "--max_steps 10" in recipe.kwargs["train_args"]
    assert "--num_train_epochs" not in recipe.kwargs["train_args"]


def test_huggingface_train_only_job_disables_model_selection_by_default(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    (generated_dir / "client.py").write_text("import model\n", encoding="utf-8")
    (generated_dir / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (generated_dir / "server_model.py").write_text("from model import Model\n", encoding="utf-8")

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)
    recipe = module.build_recipe(
        name="hf-train-only",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=1,
    )

    assert recipe.key_metric == ""
    export_root = tmp_path / "export"
    recipe.export(str(export_root))
    server_config = export_root / recipe.name / "app" / "config" / "config_fed_server.json"
    assert "IntimeModelSelector" not in server_config.read_text(encoding="utf-8")


def test_huggingface_job_template_supports_one_resolved_budget_mode():
    module = _load_module(HF_TEMPLATES / "job.py")

    requested_steps = module.build_train_args("local-model", 2, max_steps=7)
    requested_epochs = module.build_train_args("local-model", 2, num_train_epochs=3.0)
    preserved_source = module.build_train_args("local-model", 2, preserve_source_budget=True)

    assert "--max_steps 7" in requested_steps
    assert "--num_train_epochs" not in requested_steps
    assert "--num_train_epochs 3.0" in requested_epochs
    assert "--max_steps -1" in requested_epochs
    assert "--max_steps" not in preserved_source
    assert "--num_train_epochs" not in preserved_source
    assert all("--rank" not in args for args in (requested_steps, requested_epochs, preserved_source))

    with pytest.raises(ValueError, match="only one"):
        module.build_train_args("local-model", 2, max_steps=7, num_train_epochs=3.0)


@pytest.mark.parametrize(
    ("budget", "expected_steps", "expected_epochs"),
    [
        ({"max_steps": 7}, 7, 1.0),
        ({"num_train_epochs": 3.0}, -1, 3.0),
        ({"preserve_source_budget": True}, 57, 1.0),
        ({}, 10, 1.0),
    ],
)
def test_huggingface_generated_budget_overrides_source_parser_defaults(
    tmp_path, budget, expected_steps, expected_epochs
):
    transformers = pytest.importorskip("transformers", reason="requires the real Hugging Face argument parser")
    module = _load_module(HF_TEMPLATES / "job.py")

    @dataclass
    class SourceTrainingArguments(transformers.TrainingArguments):
        max_steps: int = 57
        num_train_epochs: float = 1.0

    @dataclass
    class ProjectArguments:
        model_name_or_path: str = "source-model"
        num_clients: int = 1

    parser = transformers.HfArgumentParser((ProjectArguments, SourceTrainingArguments))
    generated_args = module.build_train_args("local-model", 2, **budget)
    project_args, training_args = parser.parse_args_into_dataclasses(
        generated_args.split() + ["--output_dir", str(tmp_path), "--report_to", "none", "--use_cpu"]
    )

    assert project_args.model_name_or_path == "local-model"
    assert project_args.num_clients == 2
    assert training_args.max_steps == expected_steps
    assert training_args.num_train_epochs == expected_epochs


@pytest.mark.parametrize("max_steps", [True, 0, -1, 1.5])
def test_huggingface_job_template_rejects_invalid_programmatic_step_budgets(max_steps):
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="positive integer"):
        module.build_train_args("local-model", 2, max_steps=max_steps)


@pytest.mark.parametrize("num_train_epochs", [True, 0, -1, float("nan"), float("inf")])
def test_huggingface_job_template_rejects_invalid_programmatic_epoch_budgets(num_train_epochs):
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="finite positive number"):
        module.build_train_args("local-model", 2, num_train_epochs=num_train_epochs)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--max_steps", "0"),
        ("--max_steps", "-1"),
        ("--max_steps", "1.5"),
        ("--num_train_epochs", "0"),
        ("--num_train_epochs", "-1"),
        ("--num_train_epochs", "nan"),
        ("--num_train_epochs", "inf"),
    ],
)
def test_huggingface_job_template_cli_rejects_invalid_budgets(monkeypatch, option, value):
    module = _load_module(HF_TEMPLATES / "job.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "job.py",
            "--model_name_or_path",
            "local-model",
            "--key_metric",
            "eval_accuracy",
            option,
            value,
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        module.main()


def test_huggingface_job_template_rejects_unrepresentable_in_process_arguments():
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="Provide a model path without spaces or other whitespace"):
        module.build_train_args("model with spaces", 2)


def test_huggingface_job_template_exports_colocated_files_from_another_working_directory(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    (generated_dir / "client.py").write_text("import model\n", encoding="utf-8")
    (generated_dir / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (generated_dir / "server_model.py").write_text("from model import Model\n", encoding="utf-8")

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)
    recipe = module.build_recipe(
        name="hf-cwd-independent",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=1,
        key_metric="eval_accuracy",
    )
    assert Path.cwd() == caller_dir
    export_root = tmp_path / "export"
    recipe.export(str(export_root))

    app_dir = export_root / recipe.name / "app"
    assert (app_dir / "custom" / "client.py").is_file()
    assert (app_dir / "custom" / "server_model.py").is_file()
    assert (app_dir / "custom" / "model.py").is_file()
    client_config = json.loads((app_dir / "config" / "config_fed_client.json").read_text(encoding="utf-8"))
    executor_args = client_config["executors"][0]["executor"]["args"]
    assert executor_args["task_script_path"] == "client.py"


def test_huggingface_job_template_exports_per_site_files_from_another_working_directory(tmp_path, monkeypatch):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    job_path = generated_dir / "job.py"
    job_path.write_text((HF_TEMPLATES / "job.py").read_text(encoding="utf-8"), encoding="utf-8")
    (generated_dir / "client.py").write_text("import model\n", encoding="utf-8")
    (generated_dir / "model.py").write_text("class Model:\n    pass\n", encoding="utf-8")
    (generated_dir / "server_model.py").write_text("from model import Model\n", encoding="utf-8")

    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(job_path)
    site_args = {
        "site-1": {"train_args": "--model_name_or_path local-model --dataset_path /data/site-1 --num_clients 2"},
        "site-2": {"train_args": "--model_name_or_path local-model --dataset_path /data/site-2 --num_clients 2"},
    }
    recipe = module.build_recipe(
        name="hf-per-site-cwd-independent",
        model_name_or_path="local-model",
        num_clients=2,
        num_rounds=1,
        key_metric="eval_accuracy",
        per_site_config=site_args,
    )
    assert Path.cwd() == caller_dir
    export_root = tmp_path / "export"
    recipe.export(str(export_root))

    job_root = export_root / recipe.name
    assert (job_root / "app_server" / "custom" / "server_model.py").is_file()
    assert (job_root / "app_server" / "custom" / "model.py").is_file()
    for site_name, expected in site_args.items():
        app_dir = job_root / f"app_{site_name}"
        assert (app_dir / "custom" / "client.py").is_file()
        assert (app_dir / "custom" / "model.py").is_file()
        client_config = json.loads((app_dir / "config" / "config_fed_client.json").read_text(encoding="utf-8"))
        executor_args = client_config["executors"][0]["executor"]["args"]
        assert executor_args["task_script_path"] == "client.py"
        assert executor_args["task_script_args"] == expected["train_args"]


def test_huggingface_job_template_uses_one_simulator_topology_owner(tmp_path):
    module = _load_module(HF_TEMPLATES / "job.py")
    per_site_config = {
        "site-a": {"train_args": "--dataset_path /data/a"},
        "site-b": {"train_args": "--dataset_path /data/b"},
    }

    unified_env = module.build_sim_env(2, tmp_path / "unified")
    assert unified_env.clients is None
    assert unified_env.num_clients == 2
    assert unified_env.num_threads == 2

    named_env = module.build_sim_env(2, tmp_path / "named", per_site_config=per_site_config)
    assert named_env.clients == ["site-a", "site-b"]
    assert named_env.num_clients == 2
    assert named_env.num_threads == 2

    with pytest.raises(ValueError, match="Inconsistent number of clients"):
        module.build_sim_env(3, tmp_path / "mismatch", per_site_config=per_site_config)


def test_huggingface_job_template_rejects_deprecated_per_site_constructor_option():
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="pass per_site_config to build_recipe"):
        module.build_recipe(
            name="hf-deprecated-per-site",
            model_name_or_path="local-model",
            num_clients=2,
            num_rounds=1,
            key_metric="eval_accuracy",
            recipe_options={"per_site_config": {"site-1": {}, "site-2": {}}},
        )


@pytest.mark.parametrize(
    "train_script",
    ["client_site_2.py", str(HF_TEMPLATES / "client_with_eval.py")],
)
def test_huggingface_job_template_rejects_per_site_train_script_overrides(tmp_path, monkeypatch, train_script):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="must use the shared train_script='client.py'"):
        module.build_recipe(
            name="hf-per-site-script",
            model_name_or_path="local-model",
            num_clients=2,
            num_rounds=1,
            key_metric="eval_accuracy",
            per_site_config={"site-1": {}, "site-2": {"train_script": train_script}},
        )

    assert Path.cwd() == caller_dir


def test_huggingface_job_template_restores_cwd_when_per_site_config_is_invalid(tmp_path, monkeypatch):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    module = _load_module(HF_TEMPLATES / "job.py")

    with pytest.raises(ValueError, match="min_clients=2"):
        module.build_recipe(
            name="hf-invalid-per-site",
            model_name_or_path="local-model",
            num_clients=2,
            num_rounds=1,
            key_metric="eval_accuracy",
            per_site_config={"site-1": {}},
        )

    assert Path.cwd() == caller_dir


def test_huggingface_client_template_rejects_abbreviated_hf_arguments():
    transformers = pytest.importorskip("transformers")

    @dataclass
    class ProjectArguments:
        max_train_samples: int | None = None

    module = _load_module(HF_TEMPLATES / "client_with_eval.py")
    parser = module.make_hf_argument_parser((ProjectArguments, transformers.TrainingArguments))

    parsed, _ = parser.parse_args_into_dataclasses(args=["--output_dir", "/tmp/output", "--max_train_samples", "7"])
    assert parsed.max_train_samples == 7

    with pytest.raises(ValueError, match="max_train_samp"):
        parser.parse_args_into_dataclasses(args=["--output_dir", "/tmp/output", "--max_train_samp", "7"])


def test_huggingface_job_template_uses_public_recipe_execution_without_internal_probes():
    source = (HF_TEMPLATES / "job.py").read_text(encoding="utf-8")

    assert "FedAvgRecipe(" in source
    assert "SimEnv(" in source
    assert "recipe.execute(" in source
    assert "from nvflare.recipe import SimEnv" in source
    assert "inspect." not in source
    assert "PTModel" not in source
    assert "persistor" not in source.lower()


def test_lightning_local_persistent_state_filters_both_directions_across_rounds():
    torch = pytest.importorskip("torch")

    from nvflare.apis.dxo import DXO, DataKind, from_shareable
    from nvflare.apis.fl_context import FLContext
    from nvflare.app_common.filters import ExcludeVars

    class _Model(torch.nn.Module):
        def __init__(self, shared_value, local_value):
            super().__init__()
            self.shared = torch.nn.Parameter(torch.tensor([shared_value]))
            self.register_buffer("site_local", torch.tensor([local_value]))

    def filter_payload(state):
        shareable = DXO(data_kind=DataKind.WEIGHTS, data=dict(state)).to_shareable()
        filtered = ExcludeVars(["site_local"]).process(shareable, FLContext())
        return from_shareable(filtered).data

    server = _Model(shared_value=1.0, local_value=-1.0)
    client = _Model(shared_value=0.0, local_value=41.0)

    for expected_shared in (1.0, 2.0):
        server_to_client = filter_payload(server.state_dict())
        assert "site_local" not in server_to_client

        incompatible = client.load_state_dict(server_to_client, strict=False)
        assert incompatible.missing_keys == ["site_local"]
        assert client.site_local.item() == pytest.approx(41.0)

        with torch.no_grad():
            client.shared.add_(1.0)
        client_to_server = filter_payload(client.state_dict())
        assert "site_local" not in client_to_server

        server.load_state_dict(client_to_server, strict=False)
        assert server.shared.item() == pytest.approx(expected_shared + 1.0)
        assert client.site_local.item() == pytest.approx(41.0)


def test_custom_aggregator_template_strict_weights_use_fedavg_zero_step_handling():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel
    from nvflare.app_common.workflows.fedavg import FedAvg

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator(strict_step_weights=True)
    controller = FedAvg(num_clients=3, aggregator=aggregator)

    zero_steps = FLModel(params={"w": np.array([100.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0})
    assert controller._aggregate_one_result(zero_steps) is False
    controller._aggregate_one_result(FLModel(params={"w": np.array([2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    controller._aggregate_one_result(
        FLModel(params={"w": np.array([4.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: "3"})
    )
    result = controller._get_aggregated_result()

    # (2*1 + 4*3) / (1 + 3) = 14 / 4 = 3.5
    assert result.params["w"][0] == pytest.approx(3.5)


def test_custom_aggregator_template_carries_weighted_metrics():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(
        FLModel(
            params={"w": np.array([2.0])},
            metrics={
                "accuracy": 0.5,
                "loss": 2.0,
                "nan_metric": float("nan"),
                "flag": True,
                "numeric_string": "0.95",
            },
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    aggregator.accept_model(
        FLModel(
            params={"w": np.array([4.0])},
            metrics={"accuracy": 0.75, "loss": 1.0},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()

    assert result.metrics["accuracy"] == pytest.approx((0.5 * 1 + 0.75 * 3) / 4)
    assert result.metrics["loss"] == pytest.approx((2.0 * 1 + 1.0 * 3) / 4)
    assert result.metrics["flag"] == pytest.approx(1.0)
    assert "nan_metric" not in result.metrics
    assert "numeric_string" not in result.metrics


def test_custom_aggregator_template_disables_metrics_when_any_client_omits_them():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(
        FLModel(
            params={"w": np.array([2.0])},
            metrics={"accuracy": 0.5},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    aggregator.accept_model(
        FLModel(params={"w": np.array([4.0])}, metrics=None, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3})
    )
    result = aggregator.aggregate_model()

    assert result.params["w"][0] == pytest.approx(3.5)
    assert result.metrics is None


def test_custom_aggregator_template_uses_per_key_metric_denominators():
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(
        FLModel(
            params={"w": np.array([2.0])},
            metrics={"accuracy": 0.5, "loss": 2.0},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    aggregator.accept_model(
        FLModel(
            params={"w": np.array([4.0])},
            metrics={"accuracy": 0.75},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()

    assert result.metrics["accuracy"] == pytest.approx((0.5 * 1 + 0.75 * 3) / 4)
    assert result.metrics["loss"] == pytest.approx(2.0)


def test_custom_aggregator_template_keeps_extreme_weighted_metrics_finite():
    import math

    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    for score in (1e308, -1e308):
        aggregator.accept_model(
            FLModel(
                params={"w": np.array([0.0])},
                metrics={"score": score},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1e308},
            )
        )
    result = aggregator.aggregate_model()

    assert math.isfinite(result.metrics["score"])
    assert result.metrics["score"] == pytest.approx(0.0)


def test_custom_aggregator_template_keeps_extreme_weighted_params_finite():
    import math

    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    for value in (0.5, 0.9):
        aggregator.accept_model(
            FLModel(
                params={"w": np.array([value])},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1e308},
            )
        )
    result = aggregator.aggregate_model()

    assert math.isfinite(result.params["w"][0])
    assert result.params["w"][0] == pytest.approx(0.7)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("lazy", [False, True])
def test_custom_aggregator_rejects_nonfinite_contribution_without_partial_update(backend, invalid, lazy):
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel, ParamsType

    array = np.array if backend == "numpy" else pytest.importorskip("torch").tensor
    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()
    aggregator.accept_model(FLModel(params={"w": array([2.0])}, params_type=ParamsType.FULL, metrics={"score": 0.5}))

    class LazyRef:
        def materialize(self):
            return array([invalid])

    bad = FLModel(
        params={"w": array([10.0]), "new": array([4.0]), "bad": LazyRef() if lazy else array([invalid])},
        params_type=ParamsType.FULL,
        metrics=None,
        meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 9},
    )
    with pytest.raises(ValueError, match="non-finite parameter 'bad'"):
        aggregator.accept_model(bad)

    result = aggregator.aggregate_model()
    assert set(result.params) == {"w"}
    assert result.params["w"].tolist() == [2.0]
    assert result.params_type == ParamsType.FULL
    assert result.metrics == {"score": 0.5}
    # Aggregation reset must also leave the next round usable.
    aggregator.accept_model(FLModel(params={"w": array([6.0])}, metrics={"score": 0.9}))
    assert aggregator.aggregate_model().params["w"].tolist() == [6.0]


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("bad_values", [[[20.0, 40.0]], 8.0], ids=["extra-dimension", "scalar"])
def test_custom_aggregator_rejects_broadcast_shapes_atomically(backend, lazy, bad_values):
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    array = np.array if backend == "numpy" else pytest.importorskip("torch").tensor
    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()
    aggregator.accept_model(FLModel(params={"early": array([2.0]), "w": array([2.0, 4.0])}, metrics={"score": 0.5}))

    class LazyRef:
        def materialize(self):
            return array(bad_values)

    with pytest.raises(ValueError, match="Parameter 'w' shape mismatch"):
        aggregator.accept_model(
            FLModel(
                params={"early": array([100.0]), "new": array([4.0]), "w": LazyRef() if lazy else array(bad_values)},
                metrics=None,
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 9},
            )
        )

    assert aggregator._accepted == 1
    aggregator.accept_model(
        FLModel(
            params={"early": array([6.0]), "w": array([6.0, 8.0])},
            metrics={"score": 0.9},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()
    assert set(result.params) == {"early", "w"}
    assert result.params["early"].tolist() == pytest.approx([5.0])
    assert result.params["w"].tolist() == pytest.approx([5.0, 7.0])
    assert result.metrics == pytest.approx({"score": 0.8})


@pytest.mark.parametrize("first_type, rejected_type", [("FULL", "DIFF"), ("DIFF", "FULL")])
def test_custom_aggregator_rejects_mixed_parameter_types_and_resets(first_type, rejected_type):
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel, ParamsType

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()
    aggregator.accept_model(FLModel(params={"w": np.array([2.0])}, params_type=first_type, metrics={"score": 0.5}))
    with pytest.raises(ValueError, match="mixed parameter types"):
        aggregator.accept_model(
            FLModel(
                params={"w": np.array([100.0]), "new": np.array([4.0])},
                params_type=rejected_type,
                metrics=None,
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 9},
            )
        )
    assert aggregator._accepted == 1
    aggregator.accept_model(
        FLModel(
            params={"w": np.array([6.0])},
            params_type=first_type,
            metrics={"score": 0.9},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()
    assert set(result.params) == {"w"}
    assert result.params["w"].tolist() == pytest.approx([5.0])
    assert result.params_type == ParamsType(first_type)
    assert result.metrics == pytest.approx({"score": 0.8})

    # A new round may consistently use the other parameter type and shape.
    aggregator.accept_model(FLModel(params={"w": np.array([[7.0]])}, params_type=rejected_type))
    next_round = aggregator.aggregate_model()
    assert next_round.params_type == ParamsType(rejected_type)
    assert next_round.params["w"].tolist() == [[7.0]]


def test_custom_aggregator_template_materializes_lazy_disk_offload_refs():
    # With enable_tensor_disk_offload=True, params can arrive as lazy references
    # exposing materialize() instead of in-memory arrays. The template must
    # materialize before the weighted-sum math rather than doing value * weight
    # on the ref (which would raise TypeError).
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    class _LazyRef:
        def __init__(self, array):
            self._array = array

        def materialize(self):
            return self._array

        def __mul__(self, other):  # pragma: no cover - must never be reached
            raise TypeError("lazy ref must be materialized before weighted math")

    aggregator.accept_model(FLModel(params={"w": _LazyRef(np.array([2.0]))}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    aggregator.accept_model(FLModel(params={"w": _LazyRef(np.array([4.0]))}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3}))
    result = aggregator.aggregate_model()

    # (2*1 + 4*3) / (1 + 3) = 3.5, computed on the materialized arrays.
    assert result.params["w"][0] == pytest.approx(3.5)


def test_custom_aggregator_template_averages_per_key_with_mismatched_keys():
    # A parameter present in only one client is averaged over just that client's
    # weight (not diluted), and a key missing from the first client does not
    # raise KeyError.
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(FLModel(params={"shared": np.array([2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    aggregator.accept_model(
        FLModel(
            params={"shared": np.array([4.0]), "only_b": np.array([9.0])},
            meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )
    )
    result = aggregator.aggregate_model()

    # shared: (2*1 + 4*3)/(1+3) = 3.5 ; only_b: 9 present only in client B -> 9.0
    assert result.params["shared"][0] == pytest.approx(3.5)
    assert result.params["only_b"][0] == pytest.approx(9.0)


@pytest.mark.parametrize(
    "bad_steps",
    [
        -5,
        0,
        float("nan"),
        float("inf"),
        "abc",
        True,
        None,
        pytest.param(10**10000, id="oversized-int"),
        pytest.param(_FloatOverflow(), id="overflow"),
    ],
)
def test_custom_aggregator_template_handles_bad_step_counts_by_mode(bad_steps):
    # Negative / non-finite / non-numeric / bool / missing / overflowing step
    # metadata must fall back to weight 1.0 (never corrupt or crash the average).
    import numpy as np

    from nvflare.apis.dxo import MetaKey
    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    meta = {} if bad_steps is None else {MetaKey.NUM_STEPS_CURRENT_ROUND: bad_steps}
    aggregator.accept_model(FLModel(params={"w": np.array([2.0])}, meta=meta))
    aggregator.accept_model(FLModel(params={"w": np.array([4.0])}, meta=meta))
    result = aggregator.aggregate_model()

    # Both weights coerced to 1.0 -> plain mean (2 + 4) / 2 = 3.0.
    assert result.params["w"][0] == pytest.approx(3.0)

    strict = module.WeightedAggregator(strict_step_weights=True)
    strict.accept_model(FLModel(params={"w": np.array([1.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}))
    with pytest.raises(ValueError, match="finite positive NUM_STEPS_CURRENT_ROUND"):
        strict.accept_model(FLModel(params={"w": np.array([4.0])}, meta=meta))
    assert strict.aggregate_model().params["w"][0] == pytest.approx(1.0)


def test_custom_aggregator_template_resets_between_rounds():
    import numpy as np

    from nvflare.app_common.abstract.fl_model import FLModel

    module = _load_module(SHARED_TEMPLATES / "aggregator.py")
    aggregator = module.WeightedAggregator()

    aggregator.accept_model(FLModel(params={"w": np.array([1.0])}))
    aggregator.aggregate_model()

    # aggregate_model resets stats; a second aggregate with no accepts must fail.
    with pytest.raises(RuntimeError):
        aggregator.aggregate_model()


def test_lightning_eval_template_validates_metrics_without_metadata_override():
    torch = pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")
    from torch.utils.data import DataLoader, TensorDataset

    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    class ToyLightning(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.layer(x)

        def validation_step(self, batch, batch_idx):
            features, labels = batch
            loss = torch.nn.functional.cross_entropy(self(features), labels)
            self.log("val_loss", loss, on_step=False, on_epoch=True)
            self.log("neg_val_loss", -loss, on_step=False, on_epoch=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    loader = DataLoader(TensorDataset(torch.randn(6, 4), torch.randint(0, 2, (6,))), batch_size=3)
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_progress_bar=False, devices=1)

    model = ToyLightning()
    metrics = module.validate_global_model(trainer, model, dataloaders=loader)

    assert "val_loss" in metrics
    assert metrics["neg_val_loss"] == pytest.approx(-metrics["val_loss"])
    assert not hasattr(model, "__fl_meta__")


def test_lightning_template_eval_only_mode_skips_training():
    # FedEval / evaluation-only: main(evaluate_only=True) must validate but never
    # call trainer.fit, so a converted eval-only job does not train.
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    calls = []

    class _FakeTrainer:
        callback_metrics = {"val_loss": 0.1}

        def validate(self, *a, **k):
            calls.append("validate")
            return [{"val_loss": 0.1}]

        def fit(self, *a, **k):
            calls.append("fit")

    fake = _FakeTrainer()

    class _FakeModel:
        pass

    import types

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare  # patch the module-level flare handle

    try:
        module.main(
            model=_FakeModel(),
            datamodule=object(),
            trainer_factory=lambda: fake,
            # Preserve the established fourth-positional algorithm contract.
            recipe_algorithm="fedeval",
            evaluate_only=True,
        )
    finally:
        pass

    assert "validate" in calls
    assert "fit" not in calls


@pytest.mark.parametrize("recipe_algorithm", ["fedavg", "fedce", "fedopt", "fedprox", "scaffold", "swarm", "cyclic"])
def test_lightning_template_rejects_eval_only_training_recipe(recipe_algorithm):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="only with FedEval"):
        module.main(
            model=object(),
            datamodule=object(),
            trainer_factory=lambda: pytest.fail("trainer must not be created"),
            recipe_algorithm=recipe_algorithm,
            evaluate_only=True,
        )


def test_lightning_template_requires_eval_only_for_fedeval():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="FedEval requires evaluate_only=True"):
        module.main(
            model=object(),
            datamodule=object(),
            trainer_factory=lambda: pytest.fail("trainer must not be created"),
            recipe_algorithm="fedeval",
        )


def test_lightning_template_preserves_fourth_positional_cyclic_algorithm():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    calls = []

    class _FakeTrainer:
        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"accuracy": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare

    module.main(object(), object(), _FakeTrainer, "cyclic")

    assert calls == ["fit"]


def test_lightning_template_preserves_fourth_positional_fedeval_algorithm():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    calls = []

    class _FakeTrainer:
        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"accuracy": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare

    module.main(object(), object(), _FakeTrainer, "fedeval", True)

    assert calls == ["validate"]


def test_lightning_template_rejects_boolean_fourth_positional_algorithm():
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="recipe_algorithm must be one of"):
        module.main(object(), object(), lambda: pytest.fail("trainer must not be created"), True)


@pytest.mark.parametrize("recipe_algorithm", ["Cyclic", "cyclic-pt", "FedEval", True, None])
def test_lightning_template_rejects_unknown_or_non_normalized_recipe_algorithm(recipe_algorithm):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    with pytest.raises(ValueError, match="recipe_algorithm must be one of"):
        module.should_evaluate_before_train(recipe_algorithm)


@pytest.mark.parametrize(
    "recipe_algorithm, expected",
    [
        ("fedavg", True),
        ("fedce", True),
        ("fedeval", True),
        ("fedopt", True),
        ("fedprox", True),
        ("scaffold", True),
        ("swarm", True),
        ("cyclic", False),
    ],
)
def test_lightning_template_derives_pre_fit_evaluation_from_recipe_algorithm(recipe_algorithm, expected):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")

    assert module.should_evaluate_before_train(recipe_algorithm) is expected


@pytest.mark.parametrize(
    "recipe_algorithm, expected_calls",
    [("fedavg", ["validate", "fit"]), ("cyclic", ["fit"])],
)
def test_lightning_template_skips_pre_fit_validation_only_for_cyclic(recipe_algorithm, expected_calls):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    calls = []

    class _FakeTrainer:
        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"accuracy": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

    fake_flare = types.SimpleNamespace(
        patch=lambda trainer: None,
        receive=lambda: None,
        _running=[True, False],
        is_running=lambda: fake_flare._running.pop(0) if fake_flare._running else False,
    )
    module.flare = fake_flare

    module.main(
        model=object(),
        datamodule=object(),
        trainer_factory=_FakeTrainer,
        recipe_algorithm=recipe_algorithm,
    )

    assert calls == expected_calls


@pytest.mark.parametrize("reference", ["lightning-conversion.md", "lightning-ddp-and-tracking.md"])
@pytest.mark.parametrize("recipe_algorithm, expected_calls", [("fedavg", ["validate", "fit"]), ("cyclic", ["fit"])])
def test_lightning_reference_round_loops_follow_recipe_evaluation_policy(
    monkeypatch, reference, recipe_algorithm, expected_calls
):
    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    reference_text = (LIGHTNING_TEMPLATES.parent / "references" / reference).read_text(encoding="utf-8")
    code = reference_text.split("```python\n", 1)[1].split("```", 1)[0]
    calls = []

    class Trainer:
        strategy = types.SimpleNamespace(broadcast=lambda value, src: value)

        def __init__(self, *args):
            pass

        def validate(self, *args, **kwargs):
            calls.append("validate")
            return [{"val_loss": 0.5}]

        def fit(self, *args, **kwargs):
            calls.append("fit")

        def test(self, *args, **kwargs):
            return []

    running = iter([True, False])
    monkeypatch.setattr(module.flare, "init", lambda: None)
    monkeypatch.setattr(module.flare, "patch", lambda trainer: None)
    monkeypatch.setattr(module.flare, "receive", lambda: None)
    monkeypatch.setattr(module.flare, "is_running", lambda: next(running))
    scope = {
        "flare": module.flare,
        "Trainer": Trainer,
        "trainer": Trainer(),
        "model": object(),
        "datamodule": object(),
        "recipe_algorithm": recipe_algorithm,
        "should_evaluate_before_train": module.should_evaluate_before_train,
        "validate_global_model": module.validate_global_model,
    }

    exec(compile(code, reference, "exec"), scope)

    assert calls == expected_calls


class _DummyModel:
    training = True

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def __call__(self, *_args, **_kwargs):  # pragma: no cover - never reached on empty loader
        raise AssertionError("model should not be called when the loader is empty")


def test_lightning_template_does_not_rewrite_metrics_after_validation():
    """The patched callback owns pre-fit metric capture and delivery."""
    import inspect as _inspect

    module = _load_module(LIGHTNING_TEMPLATES / "lightning_client.py")
    module_source = _inspect.getsource(module)

    assert "make_higher_is_better" not in _inspect.signature(module.main).parameters
    assert "from nvflare.app_common.abstract.fl_model import MetaKey" not in module_source
    assert "model.__fl_meta__ =" not in module_source
    main_source = _inspect.getsource(module.main)
    assert main_source.rindex("validate_global_model(") < main_source.rindex("trainer.fit(")
