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

import copy
import errno
import json
import os
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from safetensors.torch import load, load_file, save, save_file

import nvflare.app_opt.pt.disk_fedavg_components as disk
from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task, TaskCompletionStatus
from nvflare.apis.dxo import from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, FLMetaKey, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.abstract.model import make_model_learnable
from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationShapeError, AggregationValidationError
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.shareablegenerators.full_model_shareable_generator import FullModelShareableGenerator
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_common.utils.tensor_disk_offload_context import (
    _TENSOR_DISK_OFFLOAD_CONTEXT,
    _TENSOR_DISK_OFFLOAD_ROOT_DIR,
)
from nvflare.app_common.workflows.base_fedavg import _keeps_model
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.lazy_tensor_dict import _LazyRef, _TempDirRef, safetensors_refs
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.app_opt.pt.recipes.fedprox import FedProxRecipe
from nvflare.app_opt.pt.tensor_downloader import TensorDownloadable, download_tensors_to_disk
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.client.converter_utils import convert_params
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.fuel.f3.streaming.download_service import ProduceRC
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.class_utils import instantiate_class
from nvflare.fuel.utils.constants import FrameworkType
from nvflare.fuel.utils.fobs import FOBSContextKey, dots
from nvflare.fuel.utils.fobs.decomposers.via_downloader import LazyDownloadRef, LazyDownloadRefDecomposer


class Cell:
    def __init__(self):
        self.context = {FOBSContextKey.TENSOR_DISK_OFFLOAD: True}

    def get_fobs_context(self):
        return dict(self.context)

    def update_fobs_context(self, props):
        self.context.update(props)


def context(root):
    ctx = FLContext()
    ctx.set_prop(FLContextKey.APP_ROOT, str(root), private=True, sticky=False)
    ctx.set_prop(ReservedKey.RUN_NUM, "disk-fedavg-test", private=True, sticky=False)
    ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    ctx.set_prop(FLContextKey.RUN_ABORT_SIGNAL, Signal(), private=True, sticky=False)
    cell = Cell()
    engine = SimpleNamespace(get_cell=lambda: cell, fire_event=lambda *_: None)
    ctx.set_prop(ReservedKey.ENGINE, engine, private=True, sticky=False)
    return ctx


def refs(root, name, tensors, owned=True):
    directory = root / name
    directory.mkdir()
    path = directory / "model.safetensors"
    save_file(tensors, path)
    return safetensors_refs(str(path), _TempDirRef(str(directory)) if owned else None)


def model(params, client="site-1", steps=1, metrics=None, kind=ParamsType.FULL):
    return FLModel(
        params=params,
        params_type=kind,
        metrics=metrics,
        meta={"client_name": client, FLMetaKey.NUM_STEPS_CURRENT_ROUND: steps},
    )


def aggregator(root, **kwargs):
    result = disk.DiskFedAvgAggregator(**kwargs)
    result.handle_event(EventType.START_RUN, context(root))
    return result


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool])
def test_full_weights_scalar_buffers_metrics_and_cleanup(tmp_path, dtype):
    first = torch.tensor([1, 0], dtype=dtype)
    second = torch.tensor([0, 1], dtype=dtype)
    aggr = aggregator(tmp_path, aggregation_weights={"site-1": 3.0})
    aggr.accept_model(
        model(refs(tmp_path, "one", {"w": first, "count": torch.tensor(1)}), steps=2, metrics={"loss": 2.0})
    )
    aggr.accept_model(
        model(refs(tmp_path, "two", {"w": second, "count": torch.tensor(8)}), client="site-2", metrics={"loss": 9.0})
    )
    result = aggr.aggregate_model()
    expected = ((first.float() * 6 + second.float()) / 7).to(dtype if dtype.is_floating_point else torch.float32)
    assert torch.equal(result.params["w"].materialize(), expected)
    assert result.params["count"].materialize().item() == 2.0
    assert result.metrics["loss"] == 3.0
    info = result.meta[AppConstants.METRICS_AGGREGATION_INFO]
    assert [site["weight"] for site in info["site_weights"]] == [6.0, 1.0]
    assert aggr.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)["fully_matched_keys"] == 2
    assert not (tmp_path / "one").exists()
    assert not (tmp_path / "two").exists()
    assert not (tmp_path / (disk.CURRENT_MODEL + ".next")).exists()


def test_zero_step_contribution_with_disjoint_key_is_skipped(tmp_path):
    aggr = aggregator(tmp_path)
    aggr.accept_model(model(refs(tmp_path, "zero", {"b": torch.ones(1)}), client="site-1", steps=0))
    aggr.accept_model(model(refs(tmp_path, "trained", {"a": torch.full((1,), 2.0)}), client="site-2", steps=4))
    result = aggr.aggregate_model()
    assert set(result.params) == {"a"}
    assert result.params["a"].materialize().item() == 2.0


@pytest.mark.parametrize("ignored_metrics", [None, {"loss": 100.0}], ids=["no-metrics", "with-metrics"])
def test_zero_configured_weight_discards_disk_contribution(tmp_path, ignored_metrics):
    aggr = aggregator(tmp_path, aggregation_weights={"excluded": 0})
    accepted = refs(tmp_path, "accepted", {"w": torch.tensor([2.0])})
    excluded = refs(tmp_path, "excluded", {"w": torch.tensor([100.0]), "extra": torch.tensor([999.0])})
    aggr.accept_model(model(accepted, metrics={"loss": 2.0}))
    assert aggr.accept_model(model(excluded, client="excluded", metrics=ignored_metrics)) is False
    assert not (tmp_path / "excluded").exists()

    result = aggr.aggregate_model()
    assert set(result.params) == {"w"}
    torch.testing.assert_close(result.params["w"].materialize(), torch.tensor([2.0]))
    assert result.metrics == {"loss": 2.0}
    assert aggr.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)["contributors"] == ["site-1"]


def test_disk_all_zero_configured_weights_keep_the_global_model(tmp_path):
    aggr = aggregator(tmp_path, aggregation_weights={"site-1": 0, "site-2": 0})
    base = refs(tmp_path, "initial", {"w": torch.tensor([9.0])}, owned=False)
    aggr.fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(base, {}), private=True, sticky=True)
    for site in ("site-1", "site-2"):
        params = refs(tmp_path, site, {"w": torch.tensor([100.0])})
        assert aggr.accept_model(model(params, client=site, metrics={"loss": 99.0})) is False
        assert not (tmp_path / site).exists()

    result = aggr.aggregate_model()
    assert _keeps_model(result)
    assert not (tmp_path / disk.CURRENT_MODEL).exists()
    torch.testing.assert_close(base["w"].materialize(), torch.tensor([9.0]))
    assert result.metrics is None
    assert aggr.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)["accepted_contributions"] == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", [ParamsType.FULL, ParamsType.DIFF])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_matches_fedavg_parameter_rounding(tmp_path, dtype, kind, order):
    aggr = aggregator(tmp_path, aggregation_weights={"site-2": 3.0})
    generator = torch.Generator().manual_seed(731)
    values = [torch.randn(1024, generator=generator).to(dtype) for _ in range(3)]
    base = refs(tmp_path, "initial", {"w": values[2]}, owned=False)
    aggr.fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(base, {}), private=True, sticky=True)
    for i in order:
        aggr.accept_model(model(refs(tmp_path, str(i), {"w": values[i]}), client=f"site-{i + 1}", steps=2, kind=kind))
    weights = [2.0, 6.0]
    inputs = [value.float() for value in values[:2]] if dtype == torch.float16 else values[:2]
    expected = inputs[order[0]].mul(weights[order[0]])
    expected.add_(inputs[order[1]], alpha=weights[order[1]])
    expected = expected.div_(sum(weights)).to(dtype)
    if kind == ParamsType.DIFF:
        expected = values[2] + expected
    tensor = aggr.aggregate_model().params["w"].materialize()
    assert tensor.dtype == dtype
    assert torch.equal(tensor, expected)


def test_aggregation_publishes_stats_in_current_round_context(tmp_path):
    aggr = aggregator(tmp_path)
    aggr.accept_model(model(refs(tmp_path, "one", {"w": torch.ones(1)})))
    round_ctx = context(tmp_path)
    round_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=False)
    aggr.handle_event(AppEventType.BEFORE_AGGREGATION, round_ctx)
    result = aggr.aggregate_model()
    assert result.current_round == 1
    assert round_ctx.get_prop(AppConstants.AGGREGATION_STATS)["accepted_contributions"] == 1


@pytest.mark.parametrize("kind", [ParamsType.FULL, ParamsType.DIFF])
def test_sparse_keys_exclusions_and_per_key_denominator(tmp_path, kind):
    aggr = aggregator(tmp_path, exclude_vars="skip", aggregation_weights={"site-2": 3.0})
    base = refs(
        tmp_path,
        "initial",
        {"w": torch.tensor([10.0]), "only": torch.tensor([20.0]), "skip": torch.tensor(7.0)},
        owned=False,
    )
    aggr.fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(base, {}), private=True, sticky=True)
    aggr.accept_model(
        model(
            refs(tmp_path, "one", {"w": torch.tensor([2.0]), "only": torch.tensor([6.0]), "skip": torch.tensor(99.0)}),
            kind=kind,
        )
    )
    aggr.accept_model(model(refs(tmp_path, "two", {"w": torch.tensor([4.0])}), client="site-2", kind=kind))
    result = aggr.aggregate_model()
    assert result.params_type == ParamsType.FULL
    assert result.params["w"].materialize().item() == (13.5 if kind == ParamsType.DIFF else 3.5)
    assert result.params["only"].materialize().item() == (26.0 if kind == ParamsType.DIFF else 6.0)
    if kind == ParamsType.DIFF:
        assert result.params["skip"].materialize().item() == 7.0
    else:
        assert "skip" not in result.params
    assert base["w"].materialize().item() == 10.0
    stats = aggr.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
    assert stats["fully_matched_keys"] == 1
    assert stats["partially_matched_keys"] == 1
    assert stats["skipped_keys"] == 1


@pytest.mark.parametrize("bad", ["shape", "dtype", "memory", "mixed"])
def test_invalid_contribution_releases_refs_without_publication(tmp_path, bad):
    saved = tmp_path / disk.SAVED_MODEL
    save_file({"w": torch.full((2,), 9.0)}, saved)
    before = saved.read_bytes()
    aggr = aggregator(tmp_path)
    aggr.accept_model(model(refs(tmp_path, "one", {"w": torch.ones(2)})))
    value = torch.ones(1) if bad == "shape" else torch.ones(2, dtype=torch.float64 if bad == "dtype" else torch.float32)
    params = {"w": value} if bad == "memory" else refs(tmp_path, "bad", {"w": value})
    with pytest.raises((ValueError, TypeError)):
        aggr.accept_model(model(params, kind=ParamsType.DIFF if bad == "mixed" else ParamsType.FULL))
    assert len(aggr._contributions) == 1
    aggr.reset_stats()
    assert saved.read_bytes() == before
    assert not (tmp_path / disk.CURRENT_MODEL).exists()
    assert not (tmp_path / (disk.CURRENT_MODEL + ".next")).exists()
    assert not any((tmp_path / name).exists() for name in ("one", "bad"))


@pytest.mark.parametrize("owned", [True, False], ids=["owned-files", "retained-files"])
def test_metric_shape_error_rejects_the_entire_disk_round(tmp_path, owned):
    aggr = aggregator(tmp_path)
    accepted = refs(tmp_path, "accepted", {"w": torch.tensor([2.0])})
    rejected = refs(tmp_path, "rejected", {"w": torch.tensor([100.0]), "extra": torch.tensor([7.0])}, owned=owned)
    aggr.accept_model(model(accepted, metrics={"loss": torch.tensor([2.0, 3.0])}))
    with pytest.raises(AggregationValidationError, match="Shape mismatch.*loss"):
        aggr.accept_model(model(rejected, client="site-2", metrics={"accuracy": 1.0, "loss": torch.tensor([4.0])}))
    assert (tmp_path / "rejected").exists() is (not owned)
    assert len(aggr._contributions) == 1

    with pytest.raises(AggregationValidationError, match="refusing to publish"):
        aggr.aggregate_model()
    assert not (tmp_path / disk.CURRENT_MODEL).exists()
    assert not (tmp_path / "accepted").exists()


@pytest.mark.parametrize("bad_metric", [float("nan"), torch.tensor([1.0, float("nan")])], ids=["scalar", "array"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("missing_metrics", [False, True])
def test_disk_nonfinite_metric_does_not_disqualify_model(tmp_path, bad_metric, order, missing_metrics):
    aggr = aggregator(tmp_path)
    rows = [(2.0, None if missing_metrics else {"loss": 2.0}), (100.0, {"loss": bad_metric})]
    for index in order:
        value, metrics = rows[index]
        site = f"site-{index + 1}"
        params = refs(tmp_path, site, {"w": torch.tensor([value])})
        assert aggr.accept_model(model(params, client=site, metrics=metrics)) is not False

    result = aggr.aggregate_model()
    torch.testing.assert_close(load_file(tmp_path / disk.CURRENT_MODEL)["w"], torch.tensor([51.0]))
    assert result.metrics == (None if missing_metrics else {"loss": 2.0})
    assert aggr.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)["contributors"] == ["site-1", "site-2"]


@pytest.mark.parametrize(
    "loss, expected",
    [
        (torch.tensor(100.0, dtype=torch.float16), torch.tensor(100.0)),
        (torch.tensor([100.0, 50.0], dtype=torch.float16), torch.tensor([100.0, 50.0])),
        (torch.tensor([1e307], dtype=torch.float64), None),
    ],
    ids=["scalar-fp16", "vector-fp16", "overflow-fp64"],
)
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("missing_metrics", [False, True])
def test_disk_metric_overflow_keeps_valid_model_and_other_metrics(tmp_path, loss, expected, order, missing_metrics):
    aggr = aggregator(tmp_path)
    rows = [(2.0, None if missing_metrics else {"accuracy": 0.5}), (100.0, {"loss": loss, "score": 1.0})]
    for index in order:
        value, metrics = rows[index]
        site = f"site-{index + 1}"
        params = refs(tmp_path, site, {"w": torch.tensor([value])})
        assert aggr.accept_model(model(params, client=site, metrics=metrics, steps=1000)) is not False

    result = aggr.aggregate_model()
    torch.testing.assert_close(load_file(tmp_path / disk.CURRENT_MODEL)["w"], torch.tensor([51.0]))
    if missing_metrics:
        assert result.metrics is None
    else:
        assert result.metrics["accuracy"] == 0.5
        assert result.metrics["score"] == 1.0
        if expected is None:
            assert "loss" not in result.metrics
        else:
            torch.testing.assert_close(result.metrics["loss"], expected)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_disk_fedavg_normalizes_fp16_parameter_sum_before_casting(tmp_path, order):
    aggr = aggregator(tmp_path)
    for index in order:
        site = f"site-{index + 1}"
        params = refs(tmp_path, site, {"w": torch.tensor([0.5 + index], dtype=torch.float16)})
        assert aggr.accept_model(model(params, client=site, steps=40_000)) is not False

    aggr.aggregate_model()
    torch.testing.assert_close(load_file(tmp_path / disk.CURRENT_MODEL)["w"], torch.tensor([1.0], dtype=torch.float16))
    stats = aggr.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
    assert stats["contributors"] == ["site-1", "site-2"]


@pytest.mark.parametrize("bad_first", [True, False])
def test_disk_shareable_rejection_cannot_publish_partial_model(tmp_path, bad_first):
    aggr = aggregator(tmp_path, aggregation_weights={"bad": -1.0})
    current = tmp_path / disk.CURRENT_MODEL
    save_file({"w": torch.tensor([9.0])}, current)
    before = current.read_bytes()
    clients = ["valid", "bad"]
    if bad_first:
        clients.reverse()
    for client in clients:
        params = refs(tmp_path, client, {"w": torch.tensor([2.0])})
        shareable = FLModelUtils.to_shareable(model(params, client=client))
        assert aggr.accept(shareable, aggr.fl_ctx) is (client == "valid")
    assert not (tmp_path / "bad").exists()
    with pytest.raises(AggregationValidationError, match="refusing to publish"):
        aggr.aggregate(aggr.fl_ctx)
    assert current.read_bytes() == before
    assert not (tmp_path / (disk.CURRENT_MODEL + ".next")).exists()


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
@pytest.mark.parametrize("promoted_diff", [False, True])
def test_multiple_diff_rounds_accept_promoted_integer_base(tmp_path, dtype, promoted_diff):
    aggr = aggregator(tmp_path)
    base = refs(tmp_path, "initial", {"count": torch.tensor(0, dtype=dtype)}, owned=False)
    for round_number in range(2):
        aggr.fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(base, {}), private=True, sticky=True)
        aggr.accept_model(
            model(
                refs(
                    tmp_path,
                    str(round_number),
                    {"count": torch.tensor(1, dtype=torch.float32 if promoted_diff else dtype)},
                ),
                kind=ParamsType.DIFF,
            )
        )
        base = aggr.aggregate_model().params
        assert base["count"].materialize().dtype == torch.float32
        assert base["count"].materialize().item() == round_number + 1


@pytest.mark.parametrize("metrics", [None, {"nested": {"x": 2}, "loss": 4.0}])
def test_missing_and_non_scalar_metrics_follow_fedavg(tmp_path, metrics):
    aggr = aggregator(tmp_path)
    aggr.accept_model(model(refs(tmp_path, "one", {"w": torch.ones(1)}), metrics={"loss": 2.0}))
    aggr.accept_model(model(refs(tmp_path, "two", {"w": torch.ones(1)}), client="site-2", metrics=metrics))
    assert aggr.aggregate_model().metrics == (None if metrics is None else {"loss": 3.0})


@pytest.mark.parametrize(
    "second, expected",
    [
        ({"accuracy": float("inf"), "loss": 4.0}, ["accuracy"]),
        ({"loss": 4.0}, ["accuracy"]),
        ({"accuracy": 0.5, "loss": 4.0}, None),
    ],
)
def test_non_finite_metric_keys_meta_and_warning_once_per_client_and_key(tmp_path, second, expected):
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    for current_round in range(2):
        aggr.reset_stats()
        first = {"accuracy": float("nan"), "loss": 2.0}
        aggr.accept_model(model(refs(tmp_path, f"one-{current_round}", {"w": torch.ones(1)}), metrics=first))
        params = refs(tmp_path, f"two-{current_round}", {"w": torch.ones(1)})
        aggr.accept_model(model(params, client="site-2", metrics=second))
        result = aggr.aggregate_model()
        assert result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS) == expected
        assert result.metrics["loss"] == 3.0

    warned = sorted(c.args[0] for c in aggr.warning.call_args_list)
    expected_warnings = ["Skipping non-finite value of metric 'accuracy' from client 'site-1'."]
    if second.get("accuracy") == float("inf"):
        expected_warnings.append("Skipping non-finite value of metric 'accuracy' from client 'site-2'.")
    assert warned == expected_warnings


def test_non_finite_metric_keys_meta_is_not_set_when_a_client_omits_metrics(tmp_path):
    """One accepted result without metrics disables the round's metrics, so no key is reported either."""
    aggr = aggregator(tmp_path)
    aggr.accept_model(model(refs(tmp_path, "one", {"w": torch.ones(1)}), metrics={"accuracy": float("nan")}))
    aggr.accept_model(model(refs(tmp_path, "two", {"w": torch.ones(1)}), client="site-2", metrics=None))
    result = aggr.aggregate_model()
    assert result.metrics is None
    assert AppConstants.NON_FINITE_METRIC_KEYS not in result.meta


@pytest.mark.parametrize("failure", ["abort", "enospc", "corrupt", "diff"])
def test_failed_round_keeps_saved_output_and_cleans_staging(tmp_path, monkeypatch, failure):
    saved = tmp_path / disk.SAVED_MODEL
    save_file({"w": torch.tensor([9.0])}, saved)
    before = saved.read_bytes()
    aggr = aggregator(tmp_path)
    params = refs(tmp_path, "one", {"w": torch.ones(1)})
    aggr.accept_model(model(params, kind=ParamsType.DIFF if failure == "diff" else ParamsType.FULL))
    if failure == "abort":
        aggr.fl_ctx.get_run_abort_signal().trigger(True)
    elif failure == "corrupt":
        (tmp_path / "one" / "model.safetensors").write_bytes(b"broken")
    elif failure == "enospc":

        def write_partial(path, metadata, tensors):
            with open(path, "wb") as f:
                f.write(b"partial")
            raise OSError(errno.ENOSPC, "no disk space")

        monkeypatch.setattr(disk, "write_safetensors", write_partial)
    with pytest.raises(Exception):
        aggr.aggregate_model()
    assert saved.read_bytes() == before
    assert not (tmp_path / (disk.CURRENT_MODEL + ".next")).exists()
    assert not (tmp_path / "one").exists()


def test_aggregation_releases_previous_output_before_next_key(tmp_path, monkeypatch):
    aggr = aggregator(tmp_path)
    aggr.accept_model(model(refs(tmp_path, "one", {key: torch.ones(4) for key in ("a", "b", "c")})))
    original = aggr._aggregate_key
    previous = []

    def tracked(key, base):
        assert all(ref() is None for ref in previous)
        tensor = original(key, base)
        previous.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(aggr, "_aggregate_key", tracked)
    aggr.aggregate_model()
    assert all(ref() is None for ref in previous)


def test_sharded_checkpoint_saved_reload_and_stale_slots(tmp_path):
    initial = tmp_path / "initial"
    initial.mkdir()
    save_file({"a": torch.ones(1), "unlisted": torch.zeros(1)}, initial / "one.safetensors")
    save_file({"b": torch.ones(2)}, initial / "two.safetensors")
    (initial / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}})
    )
    ctx = context(tmp_path)
    persistor = disk.DiskFedAvgPersistor(str(initial))
    loaded = persistor.load_model(ctx)["weights"]
    assert set(loaded) == {"a", "b"}
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    aggr.accept_model(model(refs(tmp_path, "client", {"a": torch.full((1,), 3.0), "b": torch.full((2,), 4.0)})))
    result = aggr.aggregate_model()
    reader = TensorDownloadable(result.params, max_chunk_size=1)
    assert load(reader.produce_item(0))["a"].item() == 3.0
    persistor.save_model(make_model_learnable(result.params, {}), ctx)
    # Saving renames the same model and updates its refs; cached readers must allow this.
    assert load(reader.produce_item(1))["b"].tolist() == [4.0, 4.0]
    reader.release()
    assert not (tmp_path / disk.CURRENT_MODEL).exists()
    assert result.params["b"].materialize().tolist() == [4.0, 4.0]
    assert all(ref.file_path == str(tmp_path / disk.SAVED_MODEL) for ref in result.params.values())
    (tmp_path / disk.CURRENT_MODEL).write_bytes(b"stale")
    (tmp_path / (disk.CURRENT_MODEL + ".next")).write_bytes(b"partial")
    restarted = disk.DiskFedAvgPersistor(str(initial)).load_model(ctx)
    assert restarted["weights"]["a"].materialize().item() == 3.0


@pytest.mark.parametrize("replace_before_open", [True, False])
def test_retired_task_download_cannot_mix_checkpoint_slots(tmp_path, monkeypatch, replace_before_open):
    aggr = aggregator(tmp_path)
    ctx = aggr.fl_ctx
    persistor = disk.DiskFedAvgPersistor("unused")
    aggr.accept_model(model(refs(tmp_path, "first", {key: torch.ones(1) for key in ("a", "b")})))
    persistor.save_model(make_model_learnable(aggr.aggregate_model().params, {}), ctx)
    saved = str(tmp_path / disk.SAVED_MODEL)
    reader = TensorDownloadable(safetensors_refs(saved), max_chunk_size=1)
    _, items, state = reader.produce({}, "slow-client")
    assert load(items[0])["a"].item() == 1.0

    # Task retirement deletes its message root, but tensor downloads have their own lifetime.
    wf = WFCommServer()
    wf._engine = ctx.get_engine()
    wf._engine.new_context = lambda: ctx
    task = Task("train", Shareable())
    task.completion_status = TaskCompletionStatus.CLIENT_DEAD
    task.msg_root_id = "retired-disk-fedavg-test"
    wf._tasks.append(task)
    wf.check_tasks()
    assert wf.get_num_standing_tasks() == 0

    aggr.accept_model(model(refs(tmp_path, "next", {key: torch.full((1,), 2.0) for key in ("a", "b")})))
    replacement = make_model_learnable(aggr.aggregate_model().params, {})
    if replace_before_open:
        persistor.save_model(replacement, ctx)
        with pytest.raises(RuntimeError, match="model was replaced"):
            reader.produce(state, "slow-client")
    else:
        real_get_reader = reader._get_reader

        def acquire_then_replace(ref):
            opened = real_get_reader(ref)
            persistor.save_model(replacement, ctx)
            return opened

        monkeypatch.setattr(reader, "_get_reader", acquire_then_replace)
        _, items, _ = reader.produce(state, "slow-client")
        assert load(items[0])["b"].item() == 1.0  # The opened file, not its replaced path, owns the read.
    reader.release()


@pytest.mark.parametrize("stop_cond,failed_client", [(None, False), ("loss <= 0", False), (None, True)])
def test_existing_controller_runs_multiple_diff_rounds_and_stopping(tmp_path, stop_cond, failed_client):
    save_file({"w": torch.zeros(1)}, tmp_path / "initial.safetensors")
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    persistor = disk.DiskFedAvgPersistor(str(tmp_path / "initial.safetensors"))
    ctl = FedAvg(
        num_clients=2,
        num_rounds=3,
        aggregator=aggr,
        stop_cond=stop_cond,
        patience=1 if stop_cond else None,
        enable_tensor_disk_offload=True,
    )
    ctl.persistor = persistor
    ctl.engine = ctx.get_engine()
    ctl.fl_ctx = ctx
    ctl.abort_signal = ctx.get_run_abort_signal()
    events = []
    ctl.event = lambda event: events.append(event)
    ctl.fire_event_with_data = lambda event, *args: events.append(event)
    ctl.info = lambda *_: None
    ctl.sample_clients = lambda _: ["site-1", "site-2", "site-3"] if failed_client else ["site-1", "site-2"]
    ctl.get_num_standing_tasks = lambda: 0
    ctl._accept_train_result = lambda **_: True

    def send(task_name, targets, data, callback):
        snapshot = copy.deepcopy(data.params)
        assert snapshot["w"].materialize().item() == ctl.current_round
        task = Task(task_name, FLModelUtils.to_shareable(data))
        task.set_prop(AppConstants.TASK_PROP_CALLBACK, callback)
        task.set_prop(AppConstants.META_DATA, {})
        for client in targets:
            size = 2 if failed_client and client == "site-2" else 1
            params = refs(tmp_path, f"{ctl.current_round}-{client}", {"w": torch.ones(size)})
            ct = ClientTask(Client(client, client), task)
            ct.result = FLModelUtils.to_shareable(
                model(params, client=client, metrics={"loss": 1.0 + ctl.current_round}, kind=ParamsType.DIFF)
            )
            ctl._process_result(ct, ctx)

    ctl.send_model = send
    if failed_client:
        ctl.get_num_standing_tasks = lambda: 1
        cancelled = []
        ctl.cancel_all_tasks = lambda status: cancelled.append(status)
        with pytest.raises(RuntimeError, match="refusing to update or save"):
            ctl.run()
        assert cancelled == [TaskCompletionStatus.ERROR]
        assert ctl._received_count == 1
        assert not (tmp_path / disk.SAVED_MODEL).exists()
        assert AppEventType.AFTER_AGGREGATION not in events
        assert AppEventType.AFTER_LEARNABLE_PERSIST not in events
        return
    ctl.run()
    saved = load_file(tmp_path / disk.SAVED_MODEL)["w"].item()
    assert saved == (1.0 if stop_cond else 3.0)
    if stop_cond:
        assert load_file(tmp_path / disk.CURRENT_MODEL)["w"].item() == 2.0
    # The last round can differ from the best checkpoint retained by early stopping.
    evaluation = disk.DiskFedAvgFinalEval()
    evaluation._locate_server_models(ctx)
    name = "SRV_" + (disk.CURRENT_MODEL if stop_cond else disk.SAVED_MODEL)
    assert list(evaluation._server_models) == [name]
    final = evaluation._load_validation_content(name, None, ctx)
    assert final.data["w"].materialize().item() == (2.0 if stop_cond else 3.0)
    assert AppEventType.AFTER_AGGREGATION in events
    assert AppEventType.AFTER_LEARNABLE_PERSIST in events


def test_existing_controller_keeps_saved_model_when_every_site_reports_zero_steps(tmp_path):
    save_file({"w": torch.zeros(1)}, tmp_path / "initial.safetensors")
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    ctl = FedAvg(num_clients=2, num_rounds=3, aggregator=aggr, enable_tensor_disk_offload=True)
    ctl.persistor = disk.DiskFedAvgPersistor(str(tmp_path / "initial.safetensors"))
    ctl.engine = ctx.get_engine()
    ctl.fl_ctx = ctx
    ctl.abort_signal = ctx.get_run_abort_signal()
    ctl.event = lambda event: None
    ctl.fire_event_with_data = lambda *args: None
    ctl.info = lambda *_: None
    ctl.warning = MagicMock()
    ctl.sample_clients = lambda _: ["site-1", "site-2"]
    ctl.get_num_standing_tasks = lambda: 0
    ctl._accept_train_result = lambda **_: True

    def send(task_name, targets, data, callback):
        task = Task(task_name, FLModelUtils.to_shareable(data))
        task.set_prop(AppConstants.TASK_PROP_CALLBACK, callback)
        task.set_prop(AppConstants.META_DATA, {})
        steps = 0 if ctl.current_round == 1 else 1
        for client in targets:
            params = refs(tmp_path, f"{ctl.current_round}-{client}", {"w": torch.ones(1)})
            ct = ClientTask(Client(client, client), task)
            ct.result = FLModelUtils.to_shareable(model(params, client=client, steps=steps, kind=ParamsType.DIFF))
            ctl._process_result(ct, ctx)

    ctl.send_model = send
    ctl.run()

    assert load_file(tmp_path / disk.SAVED_MODEL)["w"].item() == 2.0
    assert any("keeping the global model" in call.args[0] for call in ctl.warning.call_args_list)
    assert not (tmp_path / "1-site-1").exists()
    assert not (tmp_path / "1-site-2").exists()


@pytest.mark.parametrize("steps", [0, 1], ids=["zero-steps", "zero-configured-weight"])
@pytest.mark.parametrize("sharded", [False, True], ids=["single-checkpoint", "sharded-checkpoint"])
def test_existing_controller_all_zero_rounds_count_against_patience(tmp_path, steps, sharded):
    initial_weights = {"w": torch.zeros(1), "b": torch.ones(1)}
    if sharded:
        initial = tmp_path / "model.safetensors.index.json"
        weight_map = {"w": "one.safetensors", "b": "two.safetensors"}
        for key, shard in weight_map.items():
            save_file({key: initial_weights[key]}, tmp_path / shard)
        initial.write_text(json.dumps({"weight_map": weight_map}))
    else:
        initial = tmp_path / "initial.safetensors"
        save_file(initial_weights, initial)
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator(aggregation_weights={"site-1": 0.0} if steps else None)
    aggr.fl_ctx = ctx
    ctl = FedAvg(
        num_clients=1, num_rounds=5, aggregator=aggr, stop_cond="loss <= 0", patience=2, enable_tensor_disk_offload=True
    )
    ctl.persistor = disk.DiskFedAvgPersistor(str(initial))
    ctl.engine = ctx.get_engine()
    ctl.fl_ctx = ctx
    ctl.abort_signal = ctx.get_run_abort_signal()
    ctl.event = lambda event: None
    ctl.fire_event_with_data = lambda *args: None
    ctl.info = lambda *_: None
    ctl.warning = MagicMock()
    ctl.sample_clients = lambda _: ["site-1"]
    ctl.get_num_standing_tasks = lambda: 0
    ctl._accept_train_result = lambda **_: True
    rounds = []

    def send(task_name, targets, data, callback):
        rounds.append(ctl.current_round)
        task = Task(task_name, FLModelUtils.to_shareable(data))
        task.set_prop(AppConstants.TASK_PROP_CALLBACK, callback)
        task.set_prop(AppConstants.META_DATA, {})
        params = refs(tmp_path, f"{ctl.current_round}-site-1", {"w": torch.ones(1)})
        ct = ClientTask(Client("site-1", "site-1"), task)
        ct.result = FLModelUtils.to_shareable(model(params, steps=steps, kind=ParamsType.DIFF))
        ctl._process_result(ct, ctx)

    ctl.send_model = send
    ctl.run()

    assert rounds == [0, 1]
    assert not (tmp_path / disk.CURRENT_MODEL).exists()
    assert not (tmp_path / disk.SAVED_MODEL).exists()
    evaluation = disk.DiskFedAvgFinalEval()
    assert evaluation._locate_server_models(ctx)
    name = next(iter(evaluation._server_models))
    final = evaluation._load_validation_content(name, None, ctx)
    assert set(final.data) == set(initial_weights)
    for key, tensor in initial_weights.items():
        torch.testing.assert_close(final.data[key].materialize(), tensor)


def test_scatter_and_gather_keeps_checkpoint_on_all_zero_round(tmp_path):
    save_file({"w": torch.zeros(1)}, tmp_path / "initial.safetensors")
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    persistor = disk.DiskFedAvgPersistor(str(tmp_path / "initial.safetensors"))
    sag = ScatterAndGather(min_clients=1, num_rounds=3)
    sag.aggregator = aggr
    sag.persistor = persistor
    sag.shareable_gen = FullModelShareableGenerator()
    sag._engine = SimpleNamespace(
        get_clients=lambda: ["site-1"], get_cell=lambda: None, persist_components=lambda *_, **__: None
    )
    sag._global_weights = persistor.load(ctx)
    sag.fire_event = lambda *_: None
    sag.fire_event_with_data = lambda *_: None
    sag.log_info = lambda *_: None
    sag.system_panic = MagicMock()
    values, steps, accepted = [1.0, 1.0, 2.0], [1, 0, 1], []

    def broadcast_and_wait(task, fl_ctx, **_):
        r = sag._current_round
        params = refs(tmp_path, f"r{r}", {"w": torch.full((1,), values[r])})
        accepted.append(aggr.accept(FLModelUtils.to_shareable(model(params, steps=steps[r])), fl_ctx))

    sag.broadcast_and_wait = broadcast_and_wait
    sag.control_flow(Signal(), ctx)

    sag.system_panic.assert_not_called()
    assert sag._current_round == 3
    assert accepted == [True, False, True]
    assert load_file(tmp_path / disk.SAVED_MODEL)["w"].item() == 2.0
    assert not (tmp_path / "r1").exists()


@pytest.mark.parametrize("recipe_cls", [FedAvgRecipe, FedProxRecipe])
def test_recipe_composes_disk_components_and_preserves_memory_default(tmp_path, recipe_cls):
    initial = str(tmp_path / "initial.safetensors")
    save_file({"w": torch.ones(1)}, initial)
    recipe = recipe_cls(min_clients=2, train_script="train.py", initial_ckpt=initial, enable_disk_aggregation=True)
    assert isinstance(recipe.aggregator, disk.DiskFedAvgAggregator)
    assert isinstance(recipe.model_persistor, disk.DiskFedAvgPersistor)
    assert recipe.server_expected_format == ExchangeFormat.PYTORCH
    assert recipe.enable_tensor_disk_offload
    assert recipe._create_client_runner({}) is not None
    with pytest.raises(ValueError, match="PyTorch exchange"):
        recipe._create_client_runner({"server_expected_format": ExchangeFormat.NUMPY})
    normal = recipe_cls(min_clients=2, train_script="train.py", model=torch.nn.Linear(1, 1))
    assert normal.enable_disk_aggregation is False
    assert normal.aggregator is None
    assert normal.server_expected_format == ExchangeFormat.NUMPY
    assert normal.enable_tensor_disk_offload is False


@pytest.mark.parametrize("recipe_cls", [FedAvgRecipe, FedProxRecipe])
@pytest.mark.parametrize("disk_aggregation", [False, True])
@pytest.mark.parametrize("offload", [None, False, True])
def test_recipe_disk_option_combinations(recipe_cls, disk_aggregation, offload):
    options = dict(
        min_clients=1,
        train_script="train.py",
        enable_disk_aggregation=disk_aggregation,
        enable_tensor_disk_offload=offload,
        server_expected_format=ExchangeFormat.PYTORCH,
    )
    options.update(
        {"initial_ckpt": "/server/model.safetensors"} if disk_aggregation else {"model": torch.nn.Linear(1, 1)}
    )
    if disk_aggregation and offload is False:
        with pytest.raises(ValueError, match="requires enable_tensor_disk_offload=True"):
            recipe_cls(**options)
    else:
        recipe = recipe_cls(**options)
        assert recipe.enable_tensor_disk_offload is (disk_aggregation if offload is None else offload)
        assert isinstance(recipe.aggregator, disk.DiskFedAvgAggregator) is disk_aggregation


@pytest.mark.parametrize("kind", [ParamsType.FULL, ParamsType.DIFF])
def test_numpy_client_updates_use_pytorch_exchange_and_disk_aggregation(tmp_path, kind):
    recipe = FedAvgRecipe(
        min_clients=1, train_script="train.py", initial_ckpt="/server/model.safetensors", enable_disk_aggregation=True
    )
    runner = recipe._create_client_runner({"framework": FrameworkType.NUMPY})
    assert runner._params_exchange_format == ExchangeFormat.NUMPY
    assert runner._server_expected_format == ExchangeFormat.PYTORCH
    base = {"w": torch.tensor([10.0, 20.0]), "b": torch.tensor([1.0])}
    state = {}
    native = convert_params(base, ExchangeFormat.PYTORCH, ExchangeFormat.NUMPY, state)
    update = {key: value + 2.0 for key, value in native.items()}
    if kind == ParamsType.DIFF:
        update = {key: value - native[key] for key, value in update.items()}
    wire = convert_params(update, ExchangeFormat.NUMPY, ExchangeFormat.PYTORCH, state)
    cell = MagicMock()
    cell.get_fobs_context.return_value = {}
    cell.send_request.side_effect = [
        make_reply(ReturnCode.OK, body={"status": ProduceRC.OK, "state": {}, "data": [save({key: value})]})
        for key, value in wire.items()
    ] + [make_reply(ReturnCode.OK, body={"status": ProduceRC.EOF})]
    error, received = download_tensors_to_disk("site-1", "update", 1.0, cell, root_dir=str(tmp_path))
    assert error is None
    aggr = aggregator(tmp_path)
    aggr.fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(refs(tmp_path, "base", base), {}))
    aggr.accept_model(model({key: received.make_lazy_ref(key) for key in received.keys()}, kind=kind))
    result = aggr.aggregate_model()
    for key in base:
        assert torch.equal(result.params[key].materialize(), base[key] + 2.0)


@pytest.mark.parametrize("recipe_cls", [FedAvgRecipe, FedProxRecipe])
def test_disk_recipe_requires_absolute_checkpoint_index(tmp_path, monkeypatch, recipe_cls):
    monkeypatch.chdir(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"w": "part-1.safetensors"}}))
    options = dict(min_clients=1, train_script="train.py", enable_disk_aggregation=True)
    with pytest.raises(ValueError, match="absolute server path"):
        recipe_cls(initial_ckpt=index.name, **options)
    recipe = recipe_cls(initial_ckpt=str(index), **options)
    assert recipe.model_persistor.initial_model_path == str(index)


@pytest.mark.parametrize("recipe_cls", [FedAvgRecipe, FedProxRecipe])
@pytest.mark.parametrize("exchange_format", [ExchangeFormat.NUMPY, ExchangeFormat.PYTORCH])
def test_disk_recipe_respects_explicit_exchange_format(recipe_cls, exchange_format):
    options = dict(
        min_clients=1,
        train_script="train.py",
        initial_ckpt="/server/model.safetensors",
        enable_disk_aggregation=True,
        server_expected_format=exchange_format,
    )
    if exchange_format == ExchangeFormat.NUMPY:
        with pytest.raises(ValueError, match="PyTorch exchange"):
            recipe_cls(**options)
    else:
        assert recipe_cls(**options).server_expected_format == exchange_format


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": torch.nn.Linear(1, 1)},
        {"aggregator": object()},
        {"model_persistor": object()},
        {"model_locator": object()},
        {"best_model_filename": "custom.pt"},
        {"initial_ckpt": None},
    ],
)
def test_disk_recipe_rejects_incompatible_components(tmp_path, kwargs):
    options = {"initial_ckpt": str(tmp_path / "model.safetensors"), **kwargs}
    with pytest.raises(ValueError):
        FedAvgRecipe(min_clients=1, train_script="train.py", enable_disk_aggregation=True, **options)


@pytest.mark.parametrize("recipe_cls,selected", [(FedAvgRecipe, None), (FedProxRecipe, ["site-2"])])
def test_disk_recipe_streams_final_weights_to_selected_clients(tmp_path, recipe_cls, selected, isolated_fobs):
    from nvflare.recipe import add_cross_site_evaluation, add_final_global_evaluation

    script = tmp_path / "client.py"
    script.write_text("pass\n")
    recipe = recipe_cls(
        min_clients=2,
        train_script=str(script),
        initial_ckpt=str(tmp_path / "initial.safetensors"),
        enable_disk_aggregation=True,
    )
    with pytest.raises(ValueError, match="enable_disk_aggregation=True"):
        add_cross_site_evaluation(recipe)
    add_final_global_evaluation(recipe, participating_clients=selected, validation_timeout=42)
    assert "locator_id" not in recipe._job.comp_ids
    del recipe._cse_added
    with pytest.raises(RuntimeError, match="already configured"):
        add_final_global_evaluation(recipe)

    recipe.export(str(tmp_path / "job"))
    config = json.loads(next((tmp_path / "job").rglob("config_fed_server.json")).read_text())
    _, exported = config["workflows"]
    evaluation = instantiate_class(exported["path"], exported["args"])
    ctx = context(tmp_path)
    engine = ctx.get_engine()
    clients = [Client(name, name) for name in ("site-1", "site-2")]
    engine.get_clients = lambda: clients
    engine.get_workspace = lambda: SimpleNamespace(get_run_dir=lambda _: str(tmp_path))
    evaluation._engine = engine
    evaluation.broadcast = MagicMock()
    evaluation.get_num_standing_tasks = lambda: 0
    evaluation.start_controller(ctx)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    aggr.accept_model(model(refs(tmp_path, "client", {"w": torch.tensor([7.0])})))
    final = make_model_learnable(aggr.aggregate_model().params, {})
    ctx.set_prop(AppConstants.GLOBAL_MODEL, final)
    recipe.model_persistor.save_model(final, ctx)
    evaluation.control_flow(ctx.get_run_abort_signal(), ctx)

    evaluation.broadcast.assert_called_once()
    sent = evaluation.broadcast.call_args.kwargs
    assert sent["targets"] == (selected or ["site-1", "site-2"])
    task = sent["task"]
    assert task.name == "validate" and task.timeout == 42
    assert not list((tmp_path / AppConstants.CROSS_VAL_DIR / AppConstants.CROSS_VAL_MODEL_DIR_NAME).iterdir())
    for name in sent["targets"]:
        client_task = ClientTask(Client(name, name), task)
        task.before_task_sent_cb(client_task, ctx)
        weights = from_shareable(task.data).data
        assert isinstance(weights["w"], disk._LazyRef)
        reader = TensorDownloadable(weights, max_chunk_size=1)
        assert load(reader.produce_item(0))["w"].item() == 7.0
        reader.release()
        task.after_task_sent_cb(client_task, ctx)


def test_disk_final_evaluation_rejects_untracked_or_missing_checkpoint(tmp_path):
    ctx = context(tmp_path)
    evaluation = disk.DiskFedAvgFinalEval()
    with pytest.raises(ValueError, match="disk-backed global model"):
        evaluation._locate_server_models(ctx)

    initial = refs(tmp_path, "initial", {"w": torch.zeros(1)})
    ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(initial, {}))
    with pytest.raises(ValueError, match="aggregation output"):
        evaluation._locate_server_models(ctx)

    saved = tmp_path / disk.SAVED_MODEL
    save_file({"w": torch.ones(1)}, saved)
    ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(safetensors_refs(str(saved)), {}))
    saved.unlink()
    with pytest.raises(FileNotFoundError):
        evaluation._locate_server_models(ctx)


def test_disk_recipe_exports_reconstructable_diff_and_exclusions(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("pass\n")
    save_file({"w": torch.ones(1)}, tmp_path / "model.safetensors")
    recipe = FedAvgRecipe(
        min_clients=1,
        train_script=str(script),
        initial_ckpt=str(tmp_path / "model.safetensors"),
        enable_disk_aggregation=True,
        params_transfer_type=TransferType.DIFF,
        exclude_vars="skip",
        stop_cond="loss < 0.1",
    )
    assert recipe.params_transfer_type == TransferType.DIFF
    recipe.export(str(tmp_path / "job"))
    config = json.loads(next((tmp_path / "job").rglob("config_fed_server.json")).read_text())
    exported = config["workflows"][0]["args"]["aggregator"]
    assert exported["args"]["exclude_vars"] == "skip"
    rebuilt = instantiate_class(exported["path"], exported["args"])
    assert isinstance(rebuilt, disk.DiskFedAvgAggregator)
    assert rebuilt.exclude_vars == "skip"


def test_scatter_and_gather_fails_zero_step_round_with_rejected_nonzero_reply(tmp_path):
    save_file({"w": torch.zeros(1)}, tmp_path / "initial.safetensors")
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    persistor = disk.DiskFedAvgPersistor(str(tmp_path / "initial.safetensors"))
    sag = ScatterAndGather(min_clients=1, num_rounds=1)
    sag.aggregator = aggr
    sag.persistor = persistor
    sag.shareable_gen = FullModelShareableGenerator()
    sag._engine = SimpleNamespace(
        get_clients=lambda: ["site-1", "site-2"], get_cell=lambda: None, persist_components=lambda *_, **__: None
    )
    sag._global_weights = persistor.load(ctx)
    sag.fire_event = lambda *_: None
    sag.fire_event_with_data = lambda *_: None
    sag.log_info = lambda *_: None
    sag.system_panic = MagicMock()

    def broadcast_and_wait(task, fl_ctx, **_):
        params = refs(tmp_path, "zero", {"w": torch.ones(1)})
        aggr.accept(FLModelUtils.to_shareable(model(params, steps=0)), fl_ctx)
        with pytest.raises(TypeError):
            aggr.accept(FLModelUtils.to_shareable(model({}, client="site-2", steps=5)), fl_ctx)

    sag.broadcast_and_wait = broadcast_and_wait
    sag.control_flow(Signal(), ctx)

    sag.system_panic.assert_called_once()
    assert "refusing to publish" in sag.system_panic.call_args.args[0]


def test_scatter_and_gather_fails_zero_step_round_with_unconvertible_nonzero_reply(tmp_path):
    from nvflare.apis.dxo import MetaKey, from_shareable

    save_file({"w": torch.zeros(1)}, tmp_path / "initial.safetensors")
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    persistor = disk.DiskFedAvgPersistor(str(tmp_path / "initial.safetensors"))
    sag = ScatterAndGather(min_clients=1, num_rounds=1)
    sag.aggregator = aggr
    sag.persistor = persistor
    sag.shareable_gen = FullModelShareableGenerator()
    sag._engine = SimpleNamespace(
        get_clients=lambda: ["site-1", "site-2"], get_cell=lambda: None, persist_components=lambda *_, **__: None
    )
    sag._global_weights = persistor.load(ctx)
    sag.fire_event = lambda *_: None
    sag.fire_event_with_data = lambda *_: None
    sag.log_info = lambda *_: None
    sag.system_panic = MagicMock()

    def broadcast_and_wait(task, fl_ctx, **_):
        params = refs(tmp_path, "zero", {"w": torch.ones(1)})
        aggr.accept(FLModelUtils.to_shareable(model(params, steps=0)), fl_ctx)
        dxo = from_shareable(FLModelUtils.to_shareable(model({"w": torch.ones(1)}, client="site-2", steps=5)))
        dxo.meta[MetaKey.INITIAL_METRICS] = 0.8
        with pytest.raises(TypeError):
            aggr.accept(dxo.to_shareable(), fl_ctx)

    sag.broadcast_and_wait = broadcast_and_wait
    sag.control_flow(Signal(), ctx)

    sag.system_panic.assert_called_once()
    assert "refusing to publish" in sag.system_panic.call_args.args[0]


@pytest.mark.parametrize("with_zero_step", [True, False])
def test_scatter_and_gather_fails_round_with_tolerated_execution_error(tmp_path, with_zero_step):
    from nvflare.apis.fl_constant import ReturnCode
    from nvflare.apis.shareable import make_reply

    save_file({"w": torch.zeros(1)}, tmp_path / "initial.safetensors")
    ctx = context(tmp_path)
    aggr = disk.DiskFedAvgAggregator()
    aggr.fl_ctx = ctx
    persistor = disk.DiskFedAvgPersistor(str(tmp_path / "initial.safetensors"))
    sag = ScatterAndGather(min_clients=1, num_rounds=1)
    sag.aggregator = aggr
    sag.persistor = persistor
    sag.shareable_gen = FullModelShareableGenerator()
    sag._engine = SimpleNamespace(
        get_clients=lambda: ["site-1", "site-2"], get_cell=lambda: None, persist_components=lambda *_, **__: None
    )
    sag._global_weights = persistor.load(ctx)
    sag.fire_event = lambda *_: None
    sag.fire_event_with_data = lambda *_: None
    sag.log_info = lambda *_: None
    sag.log_warning = lambda *_: None
    sag.system_panic = MagicMock()
    replies = [("site-1", make_reply(ReturnCode.EXECUTION_EXCEPTION))]
    if with_zero_step:
        replies.append(("site-2", FLModelUtils.to_shareable(model({}, client="site-2", steps=0, kind=ParamsType.DIFF))))

    def broadcast_and_wait(task, fl_ctx, targets=None, **_):
        for name, reply in replies:
            client_task = ClientTask(Client(name, name), task)
            client_task.result = reply
            task.result_received_cb(client_task, fl_ctx)

    sag.broadcast_and_wait = broadcast_and_wait
    sag.control_flow(Signal(), ctx)

    sag.system_panic.assert_called_once()
    assert "no accepted contributions" in sag.system_panic.call_args.args[0]


def streamed_update(root, client, params, metrics, steps=1, kind=ParamsType.FULL):
    """Return the Shareable a disk-offload server decodes from a client update.

    Encoding, decoding, tensor streaming and the disk consumer are real; only network replies are
    fed from the sender's own TensorDownloadable. Every tensor, metric or not, arrives as a _LazyRef.
    """
    fobs.register(TensorDecomposer)
    fobs.register(LazyDownloadRefDecomposer)
    tensors = {}

    def wire(prefix, values):
        out = {}
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                tensors[prefix + key] = value
                value = LazyDownloadRef(f"{client}.job", "update", prefix + key, dots.TENSOR_DOWNLOAD)
            out[key] = value
        return out

    sent = model(wire("p.", params), client, steps, None if metrics is None else wire("m.", metrics), kind)
    payload = fobs.dumps(FLModelUtils.to_shareable(sent))
    source = TensorDownloadable(tensors, max_chunk_size=1)
    cell = MagicMock()
    cell.send_request.side_effect = [
        make_reply(
            ReturnCode.OK, body={"status": ProduceRC.OK, "state": {"i": i + 1}, "data": [source.produce_item(i)]}
        )
        for i in range(len(tensors))
    ] + [make_reply(ReturnCode.OK, body={"status": ProduceRC.EOF})]
    ctx = {
        FOBSContextKey.CELL: cell,
        FOBSContextKey.TENSOR_DISK_OFFLOAD: True,
        _TENSOR_DISK_OFFLOAD_ROOT_DIR: str(root),
        _TENSOR_DISK_OFFLOAD_CONTEXT: None,
    }
    cell.get_fobs_context.side_effect = lambda props=None: {**ctx, **(props or {})}
    return fobs.loads(payload, fobs_ctx=ctx)


def streamed_model(root, client, params, metrics, **kwargs):
    return FLModelUtils.from_shareable(streamed_update(root, client, params, metrics, **kwargs))


def comparable(metrics):
    """Metrics as plain data, keeping the type and dtype that distinguish a tensor from a float."""
    if metrics is None:
        return None
    return {
        key: (type(value).__name__, str(value.dtype), value.tolist()) if isinstance(value, torch.Tensor) else value
        for key, value in metrics.items()
    }


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_streamed_single_element_metric_is_aggregated(tmp_path, shape):
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    for client, accuracy, loss in (("site-1", 0.25, 2.0), ("site-2", 0.75, 4.0)):
        metrics = {"accuracy": torch.full(shape, accuracy), "loss": loss}
        update = streamed_model(tmp_path, client, {"w": torch.ones(2)}, metrics)
        assert isinstance(update.metrics["accuracy"], _LazyRef)
        aggr.accept_model(update)
    result = aggr.aggregate_model()
    assert result.metrics == {"accuracy": 0.5, "loss": 3.0}
    assert (result.metrics["accuracy"].shape, result.metrics["accuracy"].dtype) == (shape, torch.float32)
    assert AppConstants.NON_FINITE_METRIC_KEYS not in result.meta
    aggr.warning.assert_not_called()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_streamed_non_finite_only_target_sets_non_finite_metric_keys(tmp_path, value):
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    for current_round in range(2):
        aggr.reset_stats()
        for client in ("site-1", "site-2"):
            metrics = {"accuracy": torch.tensor(value), "loss": 1.0}
            aggr.accept_model(streamed_model(tmp_path, client, {"w": torch.ones(1)}, metrics))
        result = aggr.aggregate_model()
        assert "accuracy" not in result.metrics
        assert result.meta[AppConstants.NON_FINITE_METRIC_KEYS] == ["accuracy"]
    assert [c.args[0] for c in aggr.warning.call_args_list] == [
        "Skipping non-finite value of metric 'accuracy' from client 'site-1'.",
        "Skipping non-finite value of metric 'accuracy' from client 'site-2'.",
    ]


def _aggregate_metrics(root, mode, client_metrics, steps=1, **aggregator_kwargs):
    """Aggregate the same client metrics with every client in memory, streamed, or only the first streamed."""
    root.mkdir()
    aggr = aggregator(root, **aggregator_kwargs)
    warnings = []
    aggr.warning = warnings.append
    for index, (client, metrics) in enumerate(client_metrics):
        if mode == "streamed" or (mode == "mixed" and index == 0):
            update = streamed_model(root, client, {"w": torch.ones(1)}, metrics, steps=steps)
        else:
            params = refs(root, f"{mode}-{client}", {"w": torch.ones(1)})
            update = model(params, client=client, steps=steps, metrics=metrics)
        aggr.accept_model(update)
    result = aggr.aggregate_model()
    return comparable(result.metrics), result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS), warnings


@pytest.mark.parametrize("mode", ["streamed", "mixed"])
@pytest.mark.parametrize(
    "first, second",
    [
        (torch.tensor(0.25), torch.tensor(0.75)),
        (torch.tensor([0.25]), torch.tensor([0.75])),
        (torch.tensor(0.25, dtype=torch.float16), torch.tensor(0.75, dtype=torch.float16)),
        (torch.tensor(0.25, dtype=torch.bfloat16), torch.tensor(0.75, dtype=torch.bfloat16)),
        (torch.tensor(0.25, dtype=torch.float64), torch.tensor(0.75, dtype=torch.float64)),
        (torch.tensor(3), torch.tensor(6)),
        (torch.tensor(True), torch.tensor(False)),
        (torch.tensor(float("nan")), torch.tensor(0.5)),
        (torch.tensor(0.5), torch.tensor(float("inf"))),
        (torch.tensor(float("nan")), torch.tensor(float("nan"))),
        (torch.tensor(float("inf")), torch.tensor(float("-inf"))),
        (torch.tensor(float("nan")), 0.5),
        (torch.tensor([0.25 + 0.5j]), torch.tensor([0.75])),
    ],
)
def test_streamed_metrics_match_in_memory_aggregation(tmp_path, mode, first, second):
    client_metrics = [("site-1", {"accuracy": first, "loss": 2.0}), ("site-2", {"accuracy": second, "loss": 4.0})]
    expected = _aggregate_metrics(tmp_path / "memory", "memory", client_metrics)
    assert _aggregate_metrics(tmp_path / mode, mode, client_metrics) == expected


def _run_controller(root, mode, rounds, stop_cond, patience, aggregation_weights=None):
    """Run FedAvg on the given per-round client accuracies; record what drives selection and stopping.

    memory: built-in aggregation of in-memory updates. offload: built-in aggregation of streamed updates.
    disk: DiskFedAvgAggregator on streamed updates.
    """
    root.mkdir()
    save_file({"w": torch.zeros(1)}, root / "initial.safetensors")
    ctx = context(root)
    aggr = disk.DiskFedAvgAggregator(aggregation_weights=aggregation_weights) if mode == "disk" else None
    ctl = FedAvg(
        num_clients=2,
        num_rounds=len(rounds),
        aggregator=aggr,
        stop_cond=stop_cond,
        patience=patience,
        enable_tensor_disk_offload=mode != "memory",
        aggregation_weights=aggregation_weights,
    )
    if aggr:
        aggr.fl_ctx = ctx
        ctl.persistor = disk.DiskFedAvgPersistor(str(root / "initial.safetensors"))
    else:
        ctl.model = {"w": torch.zeros(1)}
    ctl.engine = ctx.get_engine()
    ctl.fl_ctx = ctx
    ctl.abort_signal = ctx.get_run_abort_signal()
    ctl.event = lambda event: None
    ctl.fire_event_with_data = lambda *args: None
    ctl.info = lambda *_: None
    warnings = []
    ctl.warning = warnings.append
    if aggr:
        aggr.warning = warnings.append
    ctl.sample_clients = lambda _: ["site-1", "site-2"]
    ctl.get_num_standing_tasks = lambda: 0
    ctl._accept_train_result = lambda **_: True
    record = {"sent": [], "saved": [], "aggregates": [], "warnings": warnings}
    ctl.save_model = lambda _: record["saved"].append(ctl.current_round)
    get_aggregated = ctl._get_aggregated_result

    def recorded_aggregate():
        result = get_aggregated()
        record["aggregates"].append((comparable(result.metrics), result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS)))
        return result

    ctl._get_aggregated_result = recorded_aggregate

    def send(task_name, targets, data, callback):
        record["sent"].append(ctl.current_round)
        task = Task(task_name, Shareable())
        task.set_prop(AppConstants.TASK_PROP_CALLBACK, callback)
        task.set_prop(AppConstants.META_DATA, {})
        for client, accuracy in zip(targets, rounds[ctl.current_round]):
            # An entry is the client's accuracy, or its whole metrics dict.
            metrics = accuracy if isinstance(accuracy, dict) else {"accuracy": torch.as_tensor(accuracy), "loss": 1.0}
            params = {"w": torch.full((1,), float(ctl.current_round + 1))}
            if mode == "memory":
                update = FLModelUtils.to_shareable(model(params, client=client, metrics=metrics))
            else:
                update = streamed_update(root, client, params, metrics)
            ct = ClientTask(Client(client, client), task)
            ct.result = update
            ctl._process_result(ct, ctx)

    ctl.send_model = send
    ctl.run()
    record["best"] = ctl.best_target_metric_value
    record["rounds_without_improvement"] = ctl.num_fl_rounds_without_improvement
    if isinstance(record["best"], torch.Tensor):
        record["best"] = record["best"].tolist()
    return record


nan, inf = float("nan"), float("inf")


@pytest.mark.parametrize("mode", ["offload", "disk"])
@pytest.mark.parametrize(
    "rounds, stop_cond, patience, stopped_after",
    [
        # Reviewer scenario: a finite best, then a NaN-only target round exhausts patience=1.
        ([(0.5, 0.7), (nan, nan), (0.9, 0.9)], "accuracy >= 0.95", 1, 1),
        ([(inf, inf), (0.5, 0.5)], "accuracy >= 0.95", 1, 0),
        ([(0.5, 0.7), (nan, 0.8), (0.97, 0.99)], "accuracy >= 0.95", 2, 2),
        # Equal means, exactly representable in float32, are not an improvement.
        ([(0.5, 0.75), (0.625, 0.625), (0.625, 0.625)], "accuracy >= 0.95", 1, 1),
        ([(0.5, 0.7), (nan, nan), (-inf, -inf), (0.9, 0.9)], "accuracy >= 0.95", 3, 3),
    ],
)
def test_streamed_metrics_match_in_memory_selection_and_stopping(
    tmp_path, mode, rounds, stop_cond, patience, stopped_after
):
    expected = _run_controller(tmp_path / "memory", "memory", rounds, stop_cond, patience)
    assert expected["sent"] == list(range(stopped_after + 1))
    assert _run_controller(tmp_path / mode, mode, rounds, stop_cond, patience) == expected


def test_resolving_metrics_never_loads_model_weights(tmp_path, monkeypatch):
    loaded = []
    materialize = _LazyRef.materialize

    def recording_materialize(ref):
        loaded.append(ref.key)
        return materialize(ref)

    monkeypatch.setattr(_LazyRef, "materialize", recording_materialize)
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    for client in ("site-1", "site-2"):
        params = {"w": torch.ones(4), "b": torch.ones(1)}
        metrics = {"accuracy": torch.tensor(0.5), "histogram": torch.ones(3)}
        aggr.accept_model(streamed_model(tmp_path, client, params, metrics))
    # A one-element weight ("b") is not a metric: only metric refs are read while accepting.
    assert loaded == ["m.accuracy", "m.accuracy"]
    result = aggr.aggregate_model()
    assert sorted(loaded[2:]) == ["p.b", "p.b", "p.w", "p.w"]
    assert result.metrics["accuracy"] == 0.5
    # Multi-element metric refs are never loaded and are skipped as before.
    assert "histogram" not in result.metrics
    aggr.warning.assert_called_once_with("Metric 'histogram' (_LazyRef) skipped for aggregation.")
    # Released refs leave no offload directories, although resolved metric tensors are still alive.
    assert not list(tmp_path.glob("nvflare_tensors_*"))


def test_unresolved_metric_refs_keep_previous_skip_behavior(tmp_path):
    """Refs that cannot be loaded, hold no element or have a dtype without arithmetic are skipped, not raised on."""
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    metrics = {
        "missing": torch.tensor(0.5),
        "corrupt": torch.tensor(0.5),
        "empty": torch.ones(0),
        "unsigned": torch.tensor(7, dtype=torch.uint16),
        "float8": torch.tensor(0.5).to(torch.float8_e4m3fn),
        "loss": 1.0,
    }
    update = streamed_model(tmp_path, "site-1", {"w": torch.ones(1)}, metrics)
    os.remove(update.metrics["missing"].file_path)
    with open(update.metrics["corrupt"].file_path, "wb") as corrupt:
        corrupt.write(b"\x08\x00\x00\x00\x00\x00\x00\x00{garbage")
    aggr.accept_model(update)
    result = aggr.aggregate_model()
    assert torch.equal(result.params["w"].materialize(), torch.ones(1))
    assert result.metrics == {"loss": 1.0}
    assert sorted(c.args[0] for c in aggr.warning.call_args_list) == [
        f"Metric '{key}' (_LazyRef) skipped for aggregation."
        for key in ("corrupt", "empty", "float8", "missing", "unsigned")
    ]


def test_base_fedavg_aggregate_fn_aggregates_streamed_metrics(tmp_path):
    results = [
        streamed_model(tmp_path, client, {"w": torch.ones(1)}, {"accuracy": torch.tensor(accuracy)})
        for client, accuracy in (("site-1", 0.25), ("site-2", 0.75))
    ]
    assert FedAvg.aggregate_fn(results).metrics == {"accuracy": 0.5}


@pytest.mark.parametrize("mode", ["memory", "streamed"])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
@pytest.mark.parametrize(
    "dtype, first, second, expected_dtype, expected",
    [
        (torch.float32, 0.25, 0.75, torch.float32, 0.5),
        (torch.float64, 0.25, 0.75, torch.float64, 0.5),
        (torch.float16, 0.25, 0.75, torch.float32, 0.5),
        (torch.bfloat16, 0.25, 0.75, torch.float32, 0.5),
        (torch.int64, 3, 6, torch.float32, 4.5),
        (torch.bool, True, False, torch.float32, 0.5),
        (torch.complex64, 0.25 + 1j, 0.75, torch.complex64, 0.5 + 0.5j),
    ],
    ids=["fp32", "fp64", "fp16", "bf16", "int64", "bool", "complex64"],
)
@pytest.mark.parametrize("path", ["disk", "aggregate_fn"])
def test_streamed_one_element_metric_aggregates_as_in_memory_on_main(
    tmp_path, mode, shape, dtype, first, second, expected_dtype, expected, path
):
    """The expected values are what main returns for the memory cases; there, streamed metrics are skipped."""
    updates = []
    for client, value in (("site-1", first), ("site-2", second)):
        metrics = {"accuracy": torch.full(shape, value, dtype=dtype)}
        if mode == "streamed":
            update = streamed_model(tmp_path, client, {"w": torch.ones(1)}, metrics)
            assert isinstance(update.metrics["accuracy"], _LazyRef)
        else:
            update = model(refs(tmp_path, client, {"w": torch.ones(1)}), client, metrics=metrics)
        updates.append(update)
    if path == "disk":
        aggr = aggregator(tmp_path)
        for update in updates:
            aggr.accept_model(update)
        result = aggr.aggregate_model()
    else:
        result = FedAvg.aggregate_fn(updates)
    accuracy = result.metrics["accuracy"]
    assert (accuracy.shape, accuracy.dtype, accuracy.item()) == (shape, expected_dtype, expected)


@pytest.mark.parametrize("shapes", [((), (1,)), ((1,), ())], ids=["0d-first", "1-first"])
def test_streamed_one_element_metrics_of_different_shapes_are_rejected_as_in_memory(tmp_path, shapes):
    """With offload, a metric shape mismatch fails as it does in memory; main skipped the metric and kept the update."""
    first, second = (torch.full(shape, value) for shape, value in zip(shapes, (0.25, 0.75)))
    # Built-in FedAvg rejects the second client's whole update and completes the round with the first.
    memory, offload = (
        _run_controller(tmp_path / mode, mode, [(first, second)], None, None) for mode in ("memory", "offload")
    )
    assert offload == memory
    assert offload["saved"] == [0]
    assert offload["aggregates"] == [({"accuracy": ("Tensor", "torch.float32", first.tolist()), "loss": 1.0}, None)]
    assert len(offload["warnings"]) == 1
    assert offload["warnings"][0].startswith("Discarding result from client site-2: Shape mismatch")
    # DiskFedAvgAggregator refuses to publish a round with a rejected update, so the job fails.
    with pytest.raises(RuntimeError, match="refusing to update or save the model"):
        _run_controller(tmp_path / "disk", "disk", [(first, second)], None, None)
    updates = [
        streamed_model(tmp_path, client, {"w": torch.ones(1)}, {"accuracy": value})
        for client, value in (("site-1", first), ("site-2", second))
    ]
    with pytest.raises(AggregationShapeError):
        FedAvg.aggregate_fn(updates)


@pytest.mark.parametrize("mode", ["memory", "streamed", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_low_precision_metric_at_many_steps_aggregates_in_scalar_precision(tmp_path, mode, dtype):
    """FP16/BF16 loss 10.0 at 5,000 steps per site is summed in float32, so it neither overflows nor rounds."""
    client_metrics = [(client, {"loss": torch.tensor(10.0, dtype=dtype)}) for client in ("site-1", "site-2")]
    expected = ({"loss": ("Tensor", "torch.float32", 10.0)}, None, [])
    assert _aggregate_metrics(tmp_path / mode, mode, client_metrics, steps=5000) == expected


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_low_precision_streamed_metric_at_many_steps_aggregates_in_aggregate_fn(tmp_path, dtype):
    results = [
        streamed_model(tmp_path, client, {"w": torch.ones(1)}, {"loss": torch.tensor(10.0, dtype=dtype)}, steps=5000)
        for client in ("site-1", "site-2")
    ]
    assert comparable(FedAvg.aggregate_fn(results).metrics) == {"loss": ("Tensor", "torch.float32", 10.0)}


@pytest.mark.parametrize("mode", ["memory", "streamed", "mixed"])
@pytest.mark.parametrize(
    "muted, active, expected_metrics",
    [
        ({"accuracy": 0.8}, {"accuracy": float("nan")}, None),
        (
            {"accuracy": torch.tensor(0.75), "loss": 0.5},
            {"accuracy": torch.tensor(float("nan")), "loss": 0.25},
            {"loss": 0.25},
        ),
    ],
    ids=["reviewer-case", "tensor-metrics"],
)
def test_metric_with_only_zero_weight_finite_values_is_omitted_in_disk_aggregation(
    tmp_path, mode, muted, active, expected_metrics
):
    """The zero-weight client is skipped, so a key whose other values are all non-finite is omitted."""
    client_metrics = [("muted", muted), ("active", active)]
    metrics, non_finite, warnings = _aggregate_metrics(
        tmp_path / mode, mode, client_metrics, aggregation_weights={"muted": 0.0}
    )
    assert (metrics, non_finite) == (expected_metrics, ["accuracy"])
    assert warnings == [
        "Skipping result from client muted: configured aggregation weight is 0.",
        "Skipping non-finite value of metric 'accuracy' from client 'active'.",
    ]


def test_zero_weight_client_does_not_change_disk_model_aggregation(tmp_path):
    aggr = aggregator(tmp_path, aggregation_weights={"muted": 0.0})
    aggr.accept_model(model(refs(tmp_path, "muted", {"w": torch.full((1,), 10.0)}), "muted", metrics={"a": 0.8}))
    aggr.accept_model(
        model(refs(tmp_path, "active", {"w": torch.full((1,), 2.0)}), "active", metrics={"a": float("nan")})
    )
    result = aggr.aggregate_model()
    assert result.params["w"].materialize().item() == 2.0
    assert result.metrics is None


@pytest.mark.parametrize(
    "client_metrics, weights, expected",
    [
        # A plain Python number has no shape, so it aggregates with a multi-element value as on main.
        ([("site-1", {"acc": 0.25}), ("site-2", {"acc": np.array([0.75, 1.0])})], {}, np.array([0.5, 0.625])),
    ],
    ids=["float-plus-array"],
)
def test_disk_metric_aggregation_matches_main(tmp_path, client_metrics, weights, expected):
    metrics, non_finite, warnings = _aggregate_metrics(
        tmp_path / "memory", "memory", client_metrics, aggregation_weights=weights
    )
    assert np.allclose(metrics["acc"], expected)
    assert (non_finite, warnings) == (None, [])


@pytest.mark.parametrize(
    "other", [np.array([float("nan")]), torch.full((1, 1), float("inf"))], ids=["nan-array", "inf-tensor"]
)
def test_aggregate_fn_drops_key_without_finite_value_including_disk_backed_ref(tmp_path, other):
    """A key reported only as NaN/inf, here once through a disk-backed ref, is left out by aggregate_fn."""
    save_file({"acc": torch.full((1,), float("nan"))}, tmp_path / "metric.safetensors")
    ref = safetensors_refs(str(tmp_path / "metric.safetensors"))["acc"]
    results = [
        model({"w": torch.ones(1)}, client=c, metrics={"acc": v, "loss": 1.0})
        for c, v in (("site-1", ref), ("site-2", other))
    ]
    assert FedAvg.aggregate_fn(results).metrics == {"loss": 1.0}


# One-element metrics of different dtypes that combine on main: 0.5 and 0.75 at equal weight average to 0.625
ONE_ELEMENT_DTYPE_PAIRS = [
    pytest.param(np.array([0.5]), np.array([0.75], dtype=np.longdouble), id="f64-then-longdouble"),
    pytest.param(np.array([0.75], dtype=np.longdouble), np.array([0.5]), id="longdouble-then-f64"),
    pytest.param(np.array([0.5]), np.array([0.75 + 0j]), id="f64-then-complex"),
    pytest.param(torch.tensor([0.75 + 0j]), torch.tensor([0.5]), id="torch-complex-then-f32"),
]


@pytest.mark.parametrize("first, second", ONE_ELEMENT_DTYPE_PAIRS)
def test_in_memory_one_element_metrics_of_any_dtype_combine(tmp_path, first, second):
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    for client, value in (("site-1", first), ("site-2", second)):
        params = refs(tmp_path, client, {"w": torch.ones(1)})
        aggr.accept_model(model(params, client=client, metrics={"accuracy": value}))
    value = aggr.aggregate_model().metrics["accuracy"]
    value = value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    assert complex(value.item()) == pytest.approx(0.625)
    aggr.warning.assert_not_called()


@pytest.mark.parametrize("first, second", [(torch.tensor([0.5]), torch.ones(2)), (torch.ones(2), torch.tensor([0.5]))])
def test_one_element_metric_shape_rejection_refuses_the_disk_round(tmp_path, first, second):
    """A one-element metric cannot mix with a multi-element one; the rejected round is not published."""
    aggr = aggregator(tmp_path)
    aggr.warning = MagicMock()
    aggr.accept_model(model(refs(tmp_path, "site-1", {"w": torch.full((1,), 2.0)}), "site-1", metrics={"m": first}))
    rejected = model(refs(tmp_path, "site-2", {"w": torch.full((1,), 8.0)}), "site-2", metrics={"m": second})
    with pytest.raises(AggregationShapeError):
        aggr.accept_model(rejected)
    assert [contributor for _, _, contributor in aggr._contributions] == ["site-1"]
    with pytest.raises(AggregationValidationError, match="refusing to publish"):
        aggr.aggregate_model()


@pytest.mark.parametrize("mode", ["memory", "offload", "disk"])
def test_zero_weight_finite_target_with_weighted_nan_counts_toward_patience(tmp_path, mode):
    """With patience=1 and a finite best, a round whose target is NaN once the zero-weight client is skipped stops."""
    rounds = [(0.875, 0.5), (0.75, nan), (0.875, 0.96875)]
    record = _run_controller(tmp_path / mode, mode, rounds, "accuracy >= 0.95", 1, {"site-1": 0.0})
    assert record["sent"] == [0, 1]
    assert record["aggregates"] == [
        ({"accuracy": ("Tensor", "torch.float32", 0.5), "loss": 1.0}, None),
        ({"loss": 1.0}, ["accuracy"]),
    ]
    assert record["best"] == 0.5
    assert record["rounds_without_improvement"] == 1


@pytest.mark.parametrize("mode", ["memory", "offload", "disk"])
@pytest.mark.parametrize("tensor_metrics", [False, True], ids=["float-metrics", "tensor-metrics"])
@pytest.mark.parametrize(
    "positive_round_1, sent, saved, best",
    [
        # Reviewer scenario: only the zero-weight client reports the target, as NaN; the round must not count.
        pytest.param({"loss": 1.0}, [0, 1, 2], [0, 2], 0.98, id="muted-nan"),
        # Control: a positive-weight NaN target still counts toward patience=1 and stops before round 2.
        pytest.param({"accuracy": nan, "loss": 1.0}, [0, 1], [0], 0.5, id="positive-nan"),
    ],
)
def test_zero_weight_client_non_finite_target_does_not_count_toward_patience(
    tmp_path, mode, tensor_metrics, positive_round_1, sent, saved, best
):
    """aggregation_weights={"site-1": 0.0}, patience=1: the zero-weight client is skipped, so its NaN never counts.

    disk runs DiskFedAvgAggregator; float metrics stay in memory, tensor metrics arrive as disk-backed refs.
    """

    def metrics(values):
        # float64 keeps 0.98 exact through .item().
        return {k: torch.tensor(v, dtype=torch.float64) if tensor_metrics else v for k, v in values.items()}

    rounds = [
        (metrics({"accuracy": 0.25, "loss": 1.0}), metrics({"accuracy": 0.5, "loss": 1.0})),
        (metrics({"accuracy": nan, "loss": 1.0}), metrics(positive_round_1)),
        (metrics({"accuracy": 0.25, "loss": 1.0}), metrics({"accuracy": 0.98, "loss": 1.0})),
    ]
    record = _run_controller(tmp_path / mode, mode, rounds, "accuracy >= 0.99", 1, {"site-1": 0.0})
    assert record["sent"] == sent
    assert record["saved"] == saved
    assert record["best"] == best
    expected_round_1 = ["accuracy"] if "accuracy" in positive_round_1 else None
    loss = ("Tensor", "torch.float64", 1.0) if tensor_metrics else 1.0
    assert record["aggregates"][1] == ({"loss": loss}, expected_round_1)
    # The skipped zero-weight client's NaN is never read; only an accepted client's NaN is warned about.
    expected = []
    if "accuracy" in positive_round_1:
        expected.append("Skipping non-finite value of metric 'accuracy' from client 'site-2'.")
    assert [w for w in record["warnings"] if w.startswith("Skipping non-finite")] == expected


@pytest.mark.parametrize("mode", ["memory", "offload", "disk"])
def test_non_finite_target_round_does_not_carry_into_later_rounds(tmp_path, mode):
    """Only the NaN round counts toward patience=2; later rounds omitting the target do not inherit its keys."""
    by_round = [{"accuracy": 0.5}, {"accuracy": nan}, {"loss": 1.0}, {"loss": 1.0}, {"accuracy": 0.75}]
    rounds = [({**metrics, "loss": 1.0}, {**metrics, "loss": 1.0}) for metrics in by_round]
    record = _run_controller(tmp_path / mode, mode, rounds, "accuracy >= 0.99", 2)
    assert record["sent"] == [0, 1, 2, 3, 4]
    assert record["saved"] == [0, 4]
    assert [non_finite for _, non_finite in record["aggregates"]] == [None, ["accuracy"], None, None, None]
