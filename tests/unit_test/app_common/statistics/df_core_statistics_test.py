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

import pandas as pd
import pytest

from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore


class _PythonScalarSeries:
    def sum(self):
        return 6.0

    def std(self):
        return 1.0

    def __sub__(self, _value):
        return self

    def __mul__(self, _value):
        return self


def test_statistics_accept_python_scalar_results():
    statistics = DFStatisticsCore()
    statistics.data = {"train": {"feature": _PythonScalarSeries()}}

    assert statistics.sum("train", "feature") == 6.0
    assert statistics.stddev("train", "feature") == 1.0
    assert statistics.variance_with_mean("train", "feature", global_mean=2.0, global_count=4) == 2.0


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
def test_variance_keeps_global_mean_between_adjacent_float32_values(dtype):
    # Both observations are representable, but their mean is not a float32.
    statistics = DFStatisticsCore()
    values = pd.Series([100000000, None, 100000008], dtype=dtype)
    statistics.data = {"train": pd.DataFrame({"x": values})}

    assert statistics.variance_with_mean("train", "x", global_mean=100000004.0, global_count=2) == 32.0
    assert statistics.stddev("train", "x") == pytest.approx(32**0.5)
    pd.testing.assert_series_equal(statistics.data["train"]["x"], values.rename("x"))


def test_sparse_float32_reductions_preserve_precision():
    statistics = DFStatisticsCore()
    values = pd.Series([100000000.0, None, 100000008.0], dtype=pd.SparseDtype("float32"))
    statistics.data = {"train": pd.DataFrame({"x": values})}

    assert statistics.sum("train", "x") == 200000008.0
    assert statistics.variance_with_mean("train", "x", global_mean=100000004.0, global_count=2) == 32.0
    pd.testing.assert_series_equal(statistics.data["train"]["x"], values.rename("x"))


def test_variance_does_not_overflow_on_half_precision_input():
    statistics = DFStatisticsCore()
    statistics.data = {"train": pd.DataFrame({"x": [-256, 0, 256, 0]}, dtype="float16")}

    assert statistics.variance_with_mean("train", "x", global_mean=0.0, global_count=4) == pytest.approx(131072 / 3)


def test_sum_preserves_float32_residual_and_integer_type():
    statistics = DFStatisticsCore()
    statistics.data = {"train": pd.DataFrame({"x": pd.Series([2**24, 1], dtype="float32"), "id": [2**60, 1]})}

    assert statistics.sum("train", "x") == 2**24 + 1
    assert statistics.sum("train", "id") == 2**60 + 1
