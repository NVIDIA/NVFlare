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

import pytest
import torch

from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.lazy_tensor_dict import _LazyRef
from nvflare.fuel.utils import fobs
from tests.pt_tensor_test_utils import TENSOR_LAYOUTS, make_tensor_for_layout


@pytest.fixture(autouse=True)
def _clean_fobs_state(isolated_fobs):
    """Give each test a fresh FOBS registry; isolated_fobs restores the worker FOBS registry and registration guards afterward."""
    fobs.reset()
    yield
    fobs.reset()


class TestTensorDecomposer:
    @staticmethod
    def _dump_as_sender(obj) -> bytes:
        """Serialize as the sending process: fresh registry with TensorDecomposer registered."""
        fobs.reset()
        fobs.register(TensorDecomposer)
        return fobs.dumps(obj)

    @staticmethod
    def _loads_as_receiver(data: bytes):
        """Deserialize as the receiving process: fresh registry with TensorDecomposer re-registered."""
        fobs.reset()
        fobs.register(TensorDecomposer)
        return fobs.loads(data)

    def test_parameter_round_trip_across_fobs_reset(self):
        # Regression: FOBS selects a decomposer by exact type name, so torch.nn.Parameter
        # fell through to DataClassDecomposer. The receiving process then raised
        # "Type 'torch.nn.parameter.Parameter' is not allowed" or, with the type whitelisted,
        # silently rebuilt an empty tensor from Parameter.__dict__ (GH issue #5776).
        data = self._dump_as_sender({"w": torch.nn.Parameter(torch.ones(2, 2))})

        result = self._loads_as_receiver(data)

        assert type(result["w"]) is torch.Tensor
        assert torch.equal(result["w"], torch.ones(2, 2))

    def test_named_parameters_round_trip(self):
        # dict(model.named_parameters()) is what FLModel may carry; it must survive the same
        # cross-process trip as plain tensors, preserving keys, shapes, dtypes and values.
        model = torch.nn.Linear(3, 2)
        params = dict(model.named_parameters())
        assert set(params) == {"weight", "bias"}
        payload = dict(params)
        payload["plain"] = torch.arange(3, dtype=torch.float32)

        data = self._dump_as_sender(payload)
        result = self._loads_as_receiver(data)

        assert set(result) == set(payload)
        for key, expected in payload.items():
            assert result[key].shape == expected.shape
            assert result[key].dtype == expected.dtype
            assert torch.equal(result[key], expected.detach())

    @pytest.mark.parametrize(
        "parameter",
        [
            torch.nn.Parameter(torch.ones(2, 2), requires_grad=False),
            torch.nn.Parameter(torch.tensor(3.5)),
            torch.nn.Parameter(torch.arange(6, dtype=torch.int64).reshape(2, 3), requires_grad=False),
            torch.nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)),
        ],
        ids=["no-grad", "scalar", "int64", "3d"],
    )
    def test_parameter_variants_round_trip(self, parameter):
        # Each iteration re-registers TensorDecomposer after a reset, so this also confirms
        # reset() leaves the decomposer re-registrable with torch.nn.Parameter still mapped.
        data = self._dump_as_sender({"w": parameter})
        result = self._loads_as_receiver(data)

        assert type(result["w"]) is torch.Tensor
        assert result["w"].shape == parameter.shape
        assert result["w"].dtype == parameter.dtype
        assert torch.equal(result["w"], parameter.detach())

    def test_builtin_tensor_decomposer_loads_without_registration(self):
        data = self._dump_as_sender({"w": torch.nn.Parameter(torch.ones(2, 2))})

        fobs.reset()  # receiver without TensorDecomposer
        result = fobs.loads(data)
        assert type(result["w"]) is torch.Tensor
        assert torch.equal(result["w"], torch.ones(2, 2))

    def test_unlisted_decomposer_still_requires_registration(self, monkeypatch):
        from nvflare.fuel.utils.fobs.builtin_decomposers import BUILTIN_DECOMPOSERS

        data = self._dump_as_sender({"w": torch.ones(2, 2)})
        fobs.reset()
        monkeypatch.setattr(
            "nvflare.fuel.utils.fobs.fobs.BUILTIN_DECOMPOSERS",
            BUILTIN_DECOMPOSERS - {"nvflare.app_opt.pt.decomposers.TensorDecomposer"},
        )
        with pytest.raises(ValueError, match="must be registered"):
            fobs.loads(data)

    def test_lazy_ref_alias_still_routed_to_tensor_decomposer(self):
        # Disk-backed lazy refs keep traveling the wire as the tensors they stand for:
        # the alias must stay in supported_aliases() and reach TensorDecomposer. Without
        # an active Cell, the native path rejects a ref with a specific error, which
        # proves the routing (DataClassDecomposer would instead pack its __dict__).
        aliases = TensorDecomposer().supported_aliases()
        assert _LazyRef in aliases
        assert torch.nn.Parameter in aliases

        fobs.reset()
        fobs.register(TensorDecomposer)
        with pytest.raises(RuntimeError, match="disk-backed tensors require an active Cell"):
            fobs.dumps({"r": _LazyRef("unused.safetensors", "key")})


@pytest.mark.parametrize("layout", TENSOR_LAYOUTS)
def test_fobs_round_trip_preserves_tensor_values_and_input_layout(isolated_fobs, layout):
    fobs.register(TensorDecomposer)
    tensor = make_tensor_for_layout(layout)
    assert tensor.is_contiguous() == (layout == "contiguous")
    expected, strides = tensor.clone(), tensor.stride()

    restored = fobs.loads(fobs.dumps({"weight": tensor}))

    torch.testing.assert_close(restored["weight"], expected, rtol=0, atol=0)
    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert tensor.stride() == strides
