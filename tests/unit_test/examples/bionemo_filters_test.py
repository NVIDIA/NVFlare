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

import runpy
from pathlib import Path

import pytest

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.fl_context import FLContext

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
TUTORIAL = (
    EXAMPLES
    / "tutorials/self-paced-training/part-5_federated_learning_applications_in_industries"
    / "chapter-11_federated_learning_in_healthcare_lifescience/11.2_drug_discovery/11.2.1_drug_discovery_bionemo"
)


@pytest.fixture(params=[TUTORIAL, EXAMPLES / "advanced/bionemo/downstream"], ids=["tutorial", "advanced"])
def params_filter(request):
    return runpy.run_path(str(request.param / "bionemo_filters.py"))["BioNeMoParamsFilter"]


@pytest.mark.parametrize("kind", [DataKind.WEIGHTS, DataKind.WEIGHT_DIFF])
@pytest.mark.parametrize("precision,prefix", [("fp32", "module."), ("bf16-mixed", "module.module.")])
def test_parameter_names_stay_stable_across_rounds(params_filter, kind, precision, prefix):
    weight, bias = [1.0], [2.0]
    message = DXO(kind, {"layer.weight": weight, "module.layer.bias": bias}).to_shareable()
    incoming = params_filter(precision)

    for _ in range(2):
        message = incoming.process(message, FLContext())
        result = from_shareable(message)
        assert result.data_kind == kind
        assert set(result.data) == {prefix + "layer.weight", prefix + "layer.bias"}
        assert result.data[prefix + "layer.weight"] is weight
        assert result.data[prefix + "layer.bias"] is bias


def test_conflicting_parameter_names_cannot_overwrite_each_other(params_filter):
    message = DXO(DataKind.WEIGHTS, {"layer.weight": [1.0], "module.layer.weight": [2.0]}).to_shareable()
    with pytest.raises(ValueError, match=r"module\.layer\.weight"):
        params_filter("fp32").process(message, FLContext())
