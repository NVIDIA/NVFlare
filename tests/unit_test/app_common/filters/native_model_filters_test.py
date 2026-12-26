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

from threading import Event

import numpy as np
import pytest

from nvflare.apis.dxo import DXO, DataKind, MetaKey, from_shareable
from nvflare.apis.dxo_filter import ModelParameterFilter
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_constant import FilterKey, FLModelConst
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_copy
from nvflare.apis.utils.task_utils import apply_filters
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.filters.dxo_blocker import DXOBlocker
from nvflare.app_common.filters.exclude_vars import ExcludeVars
from nvflare.app_common.filters.model_filter import ModelFilter
from nvflare.app_common.filters.percentile_privacy import PercentilePrivacy
from nvflare.app_common.filters.svt_privacy import SVTPrivacy
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, wait_for


@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
@pytest.mark.parametrize("filter_type", [ExcludeVars, PercentilePrivacy, SVTPrivacy])
def test_native_parameter_filter_matches_legacy_result(params_type, filter_type, monkeypatch):
    def new_filter():
        if filter_type is ExcludeVars:
            return ExcludeVars(exclude_vars=["head"])
        if filter_type is PercentilePrivacy:
            return PercentilePrivacy(percentile=50, gamma=0.5)
        return SVTPrivacy(fraction=1.0, gamma=0.5, tau=-1.0, replace=False)

    if filter_type is SVTPrivacy:
        # Compare the adapter independently of random draws in the existing filter.
        monkeypatch.setattr(np.random, "laplace", lambda scale, size=None: 0.0 if size is None else np.zeros(size))

    params = {"head": np.array([3.0, -4.0]), "body": np.array([1.0, 2.0])}
    model = FLModel(
        params_type=params_type,
        params=params.copy(),
        metrics={"loss": 0.25},
        optimizer_params={"step": 2},
        start_round=1,
        current_round=3,
        total_rounds=5,
        meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 4, "model_note": "keep"},
    )
    native = FLModelUtils.to_dxo(model)
    native.data["future_field"] = "keep"
    native.meta["transport_note"] = "keep"
    native.add_filter_history("EarlierFilter")
    shareable = native.to_shareable()
    shareable.set_header("extra_header", "keep")
    shareable.add_cookie("extra_cookie", "keep")
    peer = FLContextManager(identity_name="site", job_id="job").new_context()
    shareable.set_peer_context(peer)

    legacy = from_shareable(new_filter().process(FLModelUtils.to_shareable(model), FLContext()))
    assert set(legacy.data) != set(params) or any(not np.array_equal(legacy.data[k], params[k]) for k in legacy.data)

    output = apply_filters(
        "task_result_filters", shareable, FLContext(), {"train/out": [new_filter()]}, "train", FilterKey.OUT
    )
    assert output is shareable
    assert output.get_header("extra_header") == "keep"
    assert output.get_cookie("extra_cookie") == "keep"
    assert output.get_peer_context() is peer
    dxo = from_shareable(output)
    assert dxo.data_kind == DataKind.FL_MODEL
    assert dxo.data["future_field"] == "keep"
    assert dxo.meta["transport_note"] == "keep"
    assert dxo.get_filter_history() == ["EarlierFilter", filter_type.__name__]

    result = FLModelUtils.from_dxo(dxo)
    assert result.params_type == params_type
    assert result.params.keys() == legacy.data.keys()
    for name in result.params:
        np.testing.assert_array_equal(result.params[name], legacy.data[name])
    assert result.metrics == model.metrics
    assert result.optimizer_params == model.optimizer_params
    assert (result.start_round, result.current_round, result.total_rounds) == (1, 3, 5)
    assert result.meta["model_note"] == "keep"
    assert result.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 4
    if filter_type is SVTPrivacy:
        assert result.meta["svt_privacy_budget"] == legacy.meta["svt_privacy_budget"]
        assert result.meta["svt_privacy_budget"]["round"] == 3


@pytest.mark.parametrize("fraction", [0.0, 1.0])
@pytest.mark.parametrize("dtype", ["float64", "bfloat16"])
def test_native_svt_preserves_loadable_torch_parameters(monkeypatch, fraction, dtype):
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(4, 3, dtype=getattr(torch, dtype))
    module.register_buffer("counter", torch.tensor(3))
    with torch.no_grad():
        module.weight.fill_(2.0)
        module.bias.fill_(2.0)
    params = module.state_dict()
    monkeypatch.setattr(np.random, "laplace", lambda scale, size=None: 0.0 if size is None else np.zeros(size))

    shareable = FLModelUtils.to_dxo(FLModel(params=params)).to_shareable()
    filtered = SVTPrivacy(fraction=fraction, gamma=0.5, tau=-1.0, replace=False).process(shareable, FLContext())
    result = FLModelUtils.from_dxo(from_shareable(filtered)).params

    expected_value = 0.5 if fraction else 0.0
    for name in ("weight", "bias"):
        assert isinstance(result[name], torch.Tensor)
        assert result[name].device == params[name].device
        torch.testing.assert_close(result[name], torch.full_like(params[name], expected_value))
    torch.testing.assert_close(result["counter"], params["counter"])
    module.load_state_dict(result)
    assert module.weight[0, 0].item() == expected_value
    assert module.bias[0].item() == expected_value


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_native_svt_zero_steps_redacts_all_parameters_without_sampling(monkeypatch, dtype):
    torch = pytest.importorskip("torch")
    tensor_dtype = getattr(torch, dtype)
    params = {"zero": torch.zeros(16, dtype=tensor_dtype), "weight": torch.ones(16, dtype=tensor_dtype)}
    params["buffer"] = torch.tensor(3)
    model = FLModel(params_type=ParamsType.DIFF, params=params, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0})
    shareable = FLModelUtils.to_dxo(model).to_shareable()
    svt = SVTPrivacy()

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("Zero-step results must not enter SVT sampling")

    monkeypatch.setattr(np.random, "laplace", unexpected_sampling)
    result = FLModelUtils.from_dxo(from_shareable(svt.process(shareable, FLContext())))

    assert result.meta[MetaKey.NUM_STEPS_CURRENT_ROUND] == 0
    assert result.params_type == ParamsType.DIFF
    for name, parameter in params.items():
        torch.testing.assert_close(result.params[name], torch.zeros_like(parameter))
    assert result.params["buffer"].item() == 0
    assert params["buffer"].item() == 3
    assert svt.get_privacy_spent() == 0


@pytest.mark.parametrize("meta", [{}, {MetaKey.NUM_STEPS_CURRENT_ROUND: None}], ids=["absent", "none"])
def test_native_svt_uses_one_step_when_count_is_unknown(monkeypatch, meta):
    params = {"weight": np.full(4, 2.0)}
    shareable = FLModelUtils.to_dxo(FLModel(params=params, meta=meta)).to_shareable()
    calls = 0

    def no_noise(scale, size=None):
        nonlocal calls
        calls += 1
        assert calls <= 3, "SVT should select and release all values on the first pass"
        return 0.0 if size is None else np.zeros(size)

    monkeypatch.setattr(np.random, "laplace", no_noise)
    svt = SVTPrivacy(fraction=1.0, gamma=0.5, tau=-1.0, replace=False)
    result = FLModelUtils.from_dxo(from_shareable(svt.process(shareable, FLContext())))

    np.testing.assert_array_equal(result.params["weight"], np.full(4, 0.5))
    assert result.meta["svt_privacy_budget"]["acceptance_passes"] == 1


@pytest.mark.parametrize(
    ("steps", "value", "message"),
    [
        (1, float("nan"), "finite values in parameter 'weight'"),
        (1, float("inf"), "finite values in parameter 'weight'"),
        (float("nan"), 1.0, "finite nonnegative step count"),
        (-1, 1.0, "finite nonnegative step count"),
    ],
)
def test_native_svt_rejects_nonfinite_data_and_invalid_steps_before_sampling(monkeypatch, steps, value, message):
    model = FLModel(params={"weight": np.full(4, value)}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps})
    shareable = FLModelUtils.to_dxo(model).to_shareable()

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("Invalid results must not enter SVT sampling")

    monkeypatch.setattr(np.random, "laplace", unexpected_sampling)
    with pytest.raises(ContentBlockedException, match=message):
        SVTPrivacy().process(shareable, FLContext())


@pytest.mark.parametrize("representation", ["sparse", "complex"])
def test_native_svt_blocks_unsupported_torch_parameters(representation):
    torch = pytest.importorskip("torch")
    param = torch.ones(2).to_sparse() if representation == "sparse" else torch.ones(2, dtype=torch.complex64)
    shareable = FLModelUtils.to_dxo(FLModel(params={"weight": param})).to_shareable()

    with pytest.raises(ContentBlockedException, match="SVTPrivacy cannot filter parameter 'weight'"):
        SVTPrivacy().process(shareable, FLContext())


def test_parameter_filter_honors_kind_selection_in_nested_collection():
    full = FLModelUtils.to_dxo(FLModel(params={"head": 1, "body": 2}))
    diff = FLModelUtils.to_dxo(FLModel(params_type=ParamsType.DIFF, params={"head": 3, "body": 4}))
    metrics = FLModelUtils.to_dxo(FLModel(metrics={"loss": 1}))
    legacy_metrics = DXO(DataKind.METRICS, {"head": 2})
    collection = DXO(
        DataKind.COLLECTION,
        {
            "full": full,
            "nested": DXO(DataKind.COLLECTION, {"diff": diff, "metrics": metrics, "legacy": legacy_metrics}),
        },
    )
    original_metrics = metrics.to_dict()
    original_legacy = legacy_metrics.to_dict()
    shareable = collection.to_shareable()

    result = from_shareable(
        ExcludeVars(exclude_vars=["head"], data_kinds=[DataKind.WEIGHT_DIFF]).process(shareable, FLContext())
    )

    assert FLModelUtils.from_dxo(result.data["full"]).params == {"head": 1, "body": 2}
    assert result.data["full"].get_filter_history() is None
    nested = result.data["nested"].data
    assert FLModelUtils.from_dxo(nested["diff"]).params == {"body": 4}
    assert nested["diff"].get_filter_history() == ["ExcludeVars"]
    assert nested["metrics"].to_dict() == original_metrics
    assert nested["legacy"].to_dict() == original_legacy


def test_nested_native_filter_does_not_change_another_recipients_model():
    native = FLModelUtils.to_dxo(FLModel(params={"head": 1, "body": 2}))
    native.add_filter_history("EarlierFilter")
    original = DXO(DataKind.COLLECTION, {"nested": DXO(DataKind.COLLECTION, {"model": native})}).to_shareable()
    first, second = make_copy(original), make_copy(original)

    ExcludeVars(exclude_vars=["head"]).process(first, FLContext())

    filtered = from_shareable(first).data["nested"].data["model"]
    untouched = from_shareable(second).data["nested"].data["model"]
    assert filtered.get_filter_history() == ["EarlierFilter", "ExcludeVars"]
    assert FLModelUtils.from_dxo(filtered).params == {"body": 2}
    assert untouched.get_filter_history() == ["EarlierFilter"]
    assert FLModelUtils.from_dxo(untouched).params == {"head": 1, "body": 2}


def test_native_parameter_filter_isolates_leaf_cookies():
    class CookieFilter(ModelParameterFilter):
        def process_dxo(self, dxo, shareable, fl_ctx):
            assert shareable.get_cookie("shared") == "original"
            shareable.add_cookie("shared", "leaf")
            shareable.add_cookie("recipient", "first")
            return dxo

    first = FLModelUtils.to_dxo(FLModel(params={"w": 1})).to_shareable()
    first.add_cookie("shared", "original")
    sibling = make_copy(first)
    sibling.set_cookie_jar(first.get_cookie_jar())
    CookieFilter([DataKind.WEIGHTS], [DataKind.WEIGHTS]).process(first, FLContext())

    for shareable in (first, sibling):
        assert shareable.get_cookie("shared") == "original"
        assert shareable.get_cookie("recipient") is None


def test_native_aware_filter_can_select_only_legacy_kinds():
    class LegacyWeightsOnly(ModelFilter):
        def process_model(self, model, fl_ctx):
            raise AssertionError("configured legacy-only filter received a native model")

    native = FLModelUtils.to_dxo(FLModel(params={"w": 1})).to_shareable()
    assert LegacyWeightsOnly([DataKind.WEIGHTS]).process(native, FLContext()) is native
    assert from_shareable(native).get_filter_history() is None


@pytest.mark.parametrize("metadata_location", ["dxo", "model"])
@pytest.mark.parametrize(
    ("key", "value"),
    [(MetaKey.PROCESSED_ALGORITHM, "other-protected-format"), ("source_datatype", {"head": "float32"})],
)
def test_plaintext_filter_rejects_protected_native_params(metadata_location, key, value):
    model = FLModel(params={"head": np.array([1.0])})
    dxo = FLModelUtils.to_dxo(model)
    meta = dxo.meta if metadata_location == "dxo" else dxo.data["meta"]
    meta[key] = value
    shareable = dxo.to_shareable()

    with pytest.raises(ContentBlockedException, match="protected native FLModel"):
        ExcludeVars(exclude_vars=["head"]).process(shareable, FLContext())

    output = from_shareable(shareable)
    np.testing.assert_array_equal(output.data["params"]["head"], [1.0])
    assert output.get_filter_history() is None


@pytest.mark.parametrize(
    "data", [{"params": []}, {"params": {"w": 1}, "params_type": "unknown"}, {"params_type": "DIFF"}]
)
def test_invalid_native_parameter_payload_is_blocked(data):
    with pytest.raises(ContentBlockedException, match="Native FLModel"):
        ExcludeVars(exclude_vars=["w"]).process(DXO(DataKind.FL_MODEL, data).to_shareable(), FLContext())


@pytest.mark.parametrize("data", [{"w": 1.0}, {"metrics": {"loss": 1.0}, "w": 1.0}])
def test_flat_native_parameters_are_rejected_by_filters_and_decoders(data):
    dxo = DXO(DataKind.FL_MODEL, data)
    shareable = dxo.to_shareable()
    with pytest.raises(ContentBlockedException, match="unexpected fields"):
        ExcludeVars(exclude_vars=["w"]).process(shareable, FLContext())
    with pytest.raises(ContentBlockedException, match="unexpected fields"):
        DXOBlocker([DataKind.WEIGHTS]).process(shareable, FLContext())
    with pytest.raises(ValueError, match="unexpected fields"):
        FLModelUtils.from_shareable(shareable)
    with pytest.raises(ValueError, match="unexpected fields"):
        FLModelUtils.from_dxo(dxo)


def test_native_shareable_decoder_preserves_model_fields_and_prefers_round_headers():
    original = FLModel(
        params_type=ParamsType.DIFF,
        params={"w": 1.0},
        optimizer_params={"w": 2.0},
        metrics={"loss": 3.0},
        start_round=2,
        current_round=3,
        total_rounds=5,
        meta={"model": 4},
    )
    dxo = FLModelUtils.to_dxo(original)
    dxo.set_meta_prop("transport", 6)
    shareable = dxo.to_shareable()
    shareable.set_header(AppConstants.CURRENT_ROUND, 4)

    decoded = FLModelUtils.from_shareable(shareable)
    assert decoded.params_type == ParamsType.DIFF
    assert decoded.params == original.params
    assert decoded.metrics == original.metrics
    assert decoded.optimizer_params == original.optimizer_params
    assert (decoded.start_round, decoded.current_round, decoded.total_rounds) == (2, 4, 5)
    assert decoded.meta == {"model": 4, "transport": 6}


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize(
    ("data", "effective_kind"),
    [
        ({"params": {"w": 1}}, DataKind.WEIGHTS),
        ({"params": {"w": 1}, "params_type": ParamsType.DIFF}, DataKind.WEIGHT_DIFF),
        ({"metrics": {"loss": 1}}, DataKind.METRICS),
    ],
)
def test_dxo_blocker_matches_native_payload_kinds(allow, data, effective_kind):
    shareable = DXO(DataKind.FL_MODEL, data).to_shareable()
    other_kind = DataKind.WEIGHT_DIFF if effective_kind == DataKind.WEIGHTS else DataKind.WEIGHTS
    allowed_kinds = [effective_kind] if allow else [other_kind]
    blocked_kinds = [other_kind] if allow else [effective_kind]

    assert DXOBlocker(allowed_kinds, allow).process(shareable, FLContext()) is shareable
    with pytest.raises(ContentBlockedException):
        DXOBlocker(blocked_kinds, allow).process(shareable, FLContext())
    if effective_kind == DataKind.METRICS:
        model = FLModelUtils.from_shareable(shareable)
        assert model.params is None
        assert model.metrics == data["metrics"]


def test_dxo_blocker_can_still_target_the_native_envelope():
    shareable = FLModelUtils.to_dxo(FLModel(params={"w": 1})).to_shareable()
    assert DXOBlocker([DataKind.FL_MODEL], True).process(shareable, FLContext()) is shareable
    with pytest.raises(ContentBlockedException):
        DXOBlocker([DataKind.FL_MODEL]).process(shareable, FLContext())


def test_weight_filter_rejects_malformed_dxo_envelope():
    payload = Shareable()
    payload.set_header(ReservedHeaderKey.CONTENT_TYPE, "DXO")

    with pytest.raises(ContentBlockedException, match="malformed DXO"):
        ExcludeVars(exclude_vars=["w"]).process(payload, FLContext())


def test_weight_filter_rejects_malformed_native_model_metadata():
    dxo = DXO(DataKind.FL_MODEL, {"params": {"w": 1.0}, "meta": []})

    with pytest.raises(ContentBlockedException, match="Native FLModel metadata must be a dictionary"):
        ExcludeVars(exclude_vars=["w"]).process(dxo.to_shareable(), FLContext())


@pytest.mark.parametrize("filter_stage", ["quantizer", "dequantizer"])
def test_native_quantization_requires_metadata_for_every_parameter(filter_stage):
    pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer

    native = FLModelUtils.to_dxo(FLModel(params={"w": np.ones(2, dtype=np.float32)})).to_shareable()
    fl_ctx = FLContext()
    ModelQuantizer().process(native, fl_ctx)
    from_shareable(native).data["meta"]["source_datatype"].pop("w")
    filter_instance = ModelQuantizer() if filter_stage == "quantizer" else ModelDequantizer()

    with pytest.raises(ContentBlockedException, match="Native FLModel is missing"):
        filter_instance.process(native, fl_ctx)

    output = from_shareable(native)
    assert output.data["meta"][MetaKey.PROCESSED_ALGORITHM] == "float16"
    assert output.data["params"]["w"].dtype == np.float16
    assert output.get_filter_history() == ["ModelQuantizer"]


@pytest.mark.parametrize("fail", [False, True], ids=["reuses-result", "reuses-error"])
def test_native_quantizer_deduplicates_concurrent_recipients(monkeypatch, fail):
    pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer

    params = {"w": np.array([2.0, -2.0], dtype=np.float32)}
    inputs = [FLModelUtils.to_dxo(FLModel(params=params, meta={"recipient": i})).to_shareable() for i in range(2)]
    quantizer = ModelQuantizer()
    quantize = quantizer.quantization
    entered = Event()
    duplicate = Event()
    release = Event()

    def gated_quantization(params, fl_ctx):
        if entered.is_set():
            duplicate.set()
        entered.set()
        release.wait()
        if fail:
            raise ValueError("quantization failed in test")
        return quantize(params, fl_ctx)

    def run(shareable):
        if fail:
            with pytest.raises(ValueError, match="quantization failed in test"):
                quantizer.process(shareable, FLContext())
        else:
            quantizer.process(shareable, FLContext())

    monkeypatch.setattr(quantizer, "quantization", gated_quantization)
    with ThreadGroup(release) as workers:
        workers.start(run, inputs[0])
        assert entered.wait(WAIT_TIMEOUT)
        with quantizer._locks_lock:
            key, held_lock = next(iter(quantizer._quantization_locks.items()))
            observed = ObservedLock(held_lock)
            quantizer._quantization_locks[key] = observed
        workers.start(run, inputs[1])
        wait_for(lambda: observed.blocked.is_set() or duplicate.is_set())
        assert observed.blocked.is_set()

    assert not duplicate.is_set()
    assert not quantizer._quantization_locks
    assert params["w"].dtype == np.float32
    results = [from_shareable(s).data for s in inputs]
    assert [d[FLModelConst.META]["recipient"] for d in results] == [0, 1]
    if fail:
        assert all(d[FLModelConst.PARAMS] is params for d in results)
    else:
        first, second = results
        assert first[FLModelConst.PARAMS] is not second[FLModelConst.PARAMS]
        for result in results:
            np.testing.assert_array_equal(result[FLModelConst.PARAMS]["w"], params["w"].astype(np.float16))
            assert result[FLModelConst.PARAMS]["w"].dtype == np.float16
        first[FLModelConst.META]["quant_state"]["w"]["test"] = True
        assert "test" not in second[FLModelConst.META]["quant_state"]["w"]


@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
@pytest.mark.parametrize("algorithm", ["float16", "int4"])
def test_native_quantizer_and_dequantizer_preserve_envelope(params_type, algorithm):
    pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
    from nvflare.fuel.utils import fobs

    model = FLModel(
        params_type=params_type,
        params={"w": np.array([1.5, -1.5] * 64, dtype=np.float32)},
        metrics={"loss": 1},
        meta={"tag": 2},
    )
    shareable = FLModelUtils.to_dxo(model).to_shareable()
    shareable.add_cookie("attempt", "preserve")
    fl_ctx = FLContext()

    assert ModelQuantizer(algorithm).process(shareable, fl_ctx) is shareable
    encoded = from_shareable(shareable)
    assert encoded.data_kind == DataKind.FL_MODEL
    expected_dtype = np.float16 if algorithm == "float16" else np.uint8
    assert encoded.data["params"]["w"].dtype == expected_dtype
    assert encoded.data["meta"][MetaKey.PROCESSED_ALGORITHM] == algorithm
    assert encoded.get_filter_history() == ["ModelQuantizer"]
    assert model.params["w"].dtype == np.float32

    # Reapplying the same quantizer keeps the existing representation intact.
    encoded.data["meta"][MetaKey.PROCESSED_ALGORITHM] = algorithm.upper()
    assert ModelQuantizer(algorithm).process(shareable, fl_ctx) is shareable
    repeated = from_shareable(shareable)
    np.testing.assert_array_equal(repeated.data["params"]["w"], encoded.data["params"]["w"])

    fobs.register(NumpyArrayDecomposer)
    shareable = Shareable.from_bytes(shareable.to_bytes())
    assert ModelDequantizer().process(shareable, fl_ctx) is shareable
    decoded = from_shareable(shareable)
    result = FLModelUtils.from_dxo(decoded)
    assert result.params_type == params_type
    assert result.params["w"].dtype == np.float32
    np.testing.assert_array_equal(result.params["w"], model.params["w"])
    assert result.metrics == model.metrics
    assert result.meta == {"tag": 2}
    assert decoded.get_filter_history() == ["ModelQuantizer", "ModelQuantizer", "ModelDequantizer"]
    assert shareable.get_cookie("attempt") == "preserve"


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_native_adaquant_round_trips_small_weight_differences(backend):
    torch = pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer
    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
    from nvflare.fuel.utils import fobs

    fobs.register(NumpyArrayDecomposer)
    fobs.register(TensorDecomposer)
    expected = np.array([-0.00005, 0.00005], dtype=np.float32)
    values = torch.from_numpy(expected.copy()) if backend == "torch" else expected.copy()
    model = FLModel(params_type=ParamsType.DIFF, params={"w": values})
    shareable = FLModelUtils.to_dxo(model).to_shareable()
    fl_ctx = FLContext()
    ModelQuantizer("adaquant").process(shareable, fl_ctx)
    quant_state = from_shareable(shareable).data["meta"]["quant_state"]["w"]
    assert quant_state["quantization_level"] >= 1

    wire = Shareable.from_bytes(shareable.to_bytes())
    ModelDequantizer().process(wire, fl_ctx)
    result = FLModelUtils.from_dxo(from_shareable(wire))
    decoded = result.params["w"]
    assert type(decoded) is type(values)
    assert decoded.dtype == values.dtype
    np.testing.assert_array_equal(np.asarray(decoded), expected)

    quant_state["quantization_level"] = 0
    with pytest.raises(ValueError, match="quantization level must be a positive integer"):
        ModelDequantizer().process(shareable, fl_ctx)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_native_adaquant_rejects_missing_norm_and_round_trips_constant(backend, isolated_fobs):
    torch = pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
    from nvflare.fuel.utils import fobs

    fobs.register(TensorDecomposer)
    varying = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    constant = np.full((2, 3), 2.0, dtype=np.float32)
    params = {"varying": varying, "constant": constant}
    if backend == "torch":
        params = {name: torch.from_numpy(value) for name, value in params.items()}
    shareable = FLModelUtils.to_dxo(FLModel(params=params)).to_shareable()
    ctx = FLContext()
    ModelQuantizer("adaquant").process(shareable, ctx)
    wire = shareable.to_bytes()

    complete = Shareable.from_bytes(wire)
    ModelDequantizer().process(complete, ctx)
    decoded = FLModelUtils.from_shareable(complete).params
    np.testing.assert_array_equal(np.asarray(decoded["constant"]), constant)
    np.testing.assert_allclose(np.asarray(decoded["varying"]), varying, atol=0.008)

    incomplete = Shareable.from_bytes(wire)
    state = from_shareable(incomplete).data["meta"]["quant_state"]["varying"]
    del state["norm"]
    with pytest.raises(ValueError, match="Invalid AdaQuant constant encoding"):
        ModelDequantizer().process(incomplete, ctx)
    encoded = from_shareable(incomplete)
    assert encoded.data["meta"][MetaKey.PROCESSED_ALGORITHM] == "adaquant"
    assert encoded.get_filter_history() == ["ModelQuantizer"]


def test_native_adaquant_round_trips_channels_last_weight(isolated_fobs):
    torch = pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
    from nvflare.fuel.utils import fobs

    fobs.register(TensorDecomposer)
    layer = torch.nn.Conv2d(3, 4, 3, bias=False).to(memory_format=torch.channels_last)
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(-0.5, 0.5, layer.weight.numel()).reshape(layer.weight.shape))
    params = layer.state_dict()
    expected = params["weight"]
    assert expected.is_contiguous(memory_format=torch.channels_last)
    assert not expected.is_contiguous()

    shareable = FLModelUtils.to_dxo(FLModel(params=params)).to_shareable()
    ctx = FLContext()
    ModelQuantizer("adaquant").process(shareable, ctx)
    state = from_shareable(shareable).data["meta"]["quant_state"]["weight"]
    assert state["quantization_level"] > 0
    wire = Shareable.from_bytes(shareable.to_bytes())
    ModelDequantizer().process(wire, ctx)
    decoded = FLModelUtils.from_shareable(wire).params["weight"]
    torch.testing.assert_close(decoded, expected, atol=0.5 / state["quantization_level"] + 1e-7, rtol=0)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_native_percentile_privacy_round_trips_zero_dimensional_numpy_parameter(dtype, isolated_fobs):
    original = np.array(0.8, dtype=dtype)
    shareable = FLModelUtils.to_dxo(FLModel(params={"w": original})).to_shareable()
    PercentilePrivacy(gamma=0.01).process(shareable, FLContext())

    decoded = Shareable.from_bytes(shareable.to_bytes())
    value = FLModelUtils.from_shareable(decoded).params["w"]
    assert isinstance(value, np.ndarray)
    assert value.shape == ()
    assert value.dtype == original.dtype
    np.testing.assert_array_equal(value, np.array(0.01, dtype=dtype))
    np.testing.assert_array_equal(original, np.array(0.8, dtype=dtype))


def test_native_float16_round_trips_zero_dimensional_numpy_parameter():
    pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
    from nvflare.fuel.utils import fobs

    fobs.register(NumpyArrayDecomposer)
    shareable = FLModelUtils.to_dxo(FLModel(params={"w": np.array(0.8, dtype=np.float32)})).to_shareable()
    fl_ctx = FLContext()
    ModelQuantizer().process(shareable, fl_ctx)
    wire = Shareable.from_bytes(shareable.to_bytes())
    ModelDequantizer().process(wire, fl_ctx)
    values = FLModelUtils.from_dxo(from_shareable(wire)).params["w"]
    assert isinstance(values, np.ndarray)
    assert values.shape == ()
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, np.array(np.float16(0.8), dtype=np.float32))


@pytest.mark.parametrize("algorithm", ["int4", "adaquant"])
def test_dequantizer_rejects_encoded_native_params_without_state(algorithm):
    pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
    from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer

    native = FLModelUtils.to_dxo(FLModel(params={"w": np.ones(128, dtype=np.float32)})).to_shareable()
    fl_ctx = FLContext()
    ModelQuantizer(algorithm).process(native, fl_ctx)
    encoded = from_shareable(native)
    assert encoded.data["params"]["w"].dtype != np.float32
    encoded.data["meta"]["quant_state"]["w"] = {}

    with pytest.raises(ValueError, match=f"Missing {algorithm.upper()} quantization state"):
        ModelDequantizer().process(native, fl_ctx)

    output = from_shareable(native)
    assert output.data["meta"][MetaKey.PROCESSED_ALGORITHM] == algorithm
    assert output.get_filter_history() == ["ModelQuantizer"]


@pytest.mark.parametrize(
    "source_dtype, error",
    [
        ("bool", "Invalid boolean pass-through"),
        ("float16", "Invalid quantization pass-through"),
        ("float32", "Expected float16 encoded values"),
    ],
)
def test_native_float16_dequantizer_rejects_inconsistent_dtype(source_dtype, error):
    pytest.importorskip("torch", reason="PyTorch is required by the model quantizer")
    from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer

    model = FLModel(
        params={"w": np.array([1, 2], dtype=np.uint8)},
        meta={
            MetaKey.PROCESSED_ALGORITHM: "float16",
            "quantized_flag": True,
            "quant_state": {"w": {}},
            "source_datatype": {"w": source_dtype},
        },
    )
    shareable = FLModelUtils.to_dxo(model).to_shareable()
    with pytest.raises(ValueError, match=error):
        ModelDequantizer().process(shareable, FLContext())

    output = from_shareable(shareable)
    assert output.data["meta"][MetaKey.PROCESSED_ALGORITHM] == "float16"
    assert output.get_filter_history() is None


@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
def test_legacy_he_filters_block_native_model_parameters(params_type, monkeypatch):
    pytest.importorskip("tenseal", reason="TenSEAL is required by HE filters")
    from nvflare.app_opt.he import decomposers
    from nvflare.app_opt.he.model_decryptor import HEModelDecryptor
    from nvflare.app_opt.he.model_encryptor import HEModelEncryptor

    monkeypatch.setattr(decomposers, "register", lambda: None)
    shareable = FLModelUtils.to_dxo(FLModel(params_type=params_type, params={"w": np.array([1.0])})).to_shareable()
    for filter_type in (HEModelEncryptor, HEModelDecryptor):
        with pytest.raises(ContentBlockedException, match=f"{filter_type.__name__} does not support native"):
            filter_type().process(shareable, FLContext())
    assert from_shareable(shareable).get_filter_history() is None
