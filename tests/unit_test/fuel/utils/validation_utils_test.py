# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

from nvflare.fuel.utils.validation_utils import (
    DefaultValuePolicy,
    check_job_name,
    check_non_empty_str,
    check_non_negative_int,
    check_number_range,
    check_positive_finite_number,
    check_positive_int,
    check_positive_number,
    normalize_config_arg,
    validate_candidate,
    validate_candidates,
)


class TestValidationUtils:
    @pytest.mark.parametrize(
        "value, result",
        [
            ("x", "x"),
            (123, 123),
            ("", ""),
            (False, None),
            ("@None", None),
            (None, ""),
            (0, ""),
            ([], ""),
            ({}, ""),
            ((), ""),
            ([1, 2, 3], [1, 2, 3]),
        ],
    )
    def test_normalize_config_arg(self, value, result):
        assert normalize_config_arg(value) == result

    @pytest.mark.parametrize(
        "name, num, min_value, max_value",
        [
            ("x", 12.34, None, None),
            ("x", 0.23, -1.0, None),
            ("x", 0, None, 1.0),
            ("x", 0, -0.01, 0.1),
        ],
    )
    def test_check_number_range(self, name, num, min_value, max_value):
        check_number_range(name, num, min_value, max_value)

    @pytest.mark.parametrize(
        "name, num, min_value, max_value",
        [
            ("x", -1.0, 0.0, None),
            ("x", "0", None, None),
            ("x", 2.0, 0.1, 1.0),
            ("x", -5, -10, -6),
            ("x", 0, "-1", None),
            ("x", 0, -1, "-2"),
        ],
    )
    def test_check_number_range_error(self, name, num, min_value, max_value):
        with pytest.raises(Exception):
            check_number_range(name, num, min_value, max_value)

    @pytest.mark.parametrize(
        "name, num",
        [
            ("x", 1),
            ("x", 100),
            ("x", 12345),
        ],
    )
    def test_check_positive_int(self, name, num):
        check_positive_int(name, num)

    @pytest.mark.parametrize(
        "name, num",
        [
            ("x", 0),
            ("x", -1.0),
            ("x", "0"),
            ("x", 2.0),
            ("x", -5),
        ],
    )
    def test_check_positive_int_error(self, name, num):
        with pytest.raises(Exception):
            check_positive_int(name, num)

    @pytest.mark.parametrize(
        "name, num",
        [
            ("x", 1),
            ("x", 100),
            ("x", 12345),
            ("x", 0.001),
            ("x", 1.3e5),
        ],
    )
    def test_check_positive_number(self, name, num):
        check_positive_number(name, num)

    @pytest.mark.parametrize(
        "name, num",
        [("x", 0), ("x", 0.0), ("x", -1.0), ("x", "0"), ("x", -5), ("x", -1.3e5)],
    )
    def test_check_positive_number_error(self, name, num):
        with pytest.raises(Exception):
            check_positive_number(name, num)

    @pytest.mark.parametrize("num", [1, 0.001, 1.3e5])
    def test_check_positive_finite_number(self, num):
        check_positive_finite_number("x", num)

    @pytest.mark.parametrize("num", [0, 0.0, -1.0, "1", None, True, float("nan"), float("inf")])
    def test_check_positive_finite_number_error(self, num):
        with pytest.raises((TypeError, ValueError), match="x must"):
            check_positive_finite_number("x", num)

    @pytest.mark.parametrize(
        "name, value",
        [
            ("x", "abc"),
            ("x", "  vsd "),
        ],
    )
    def test_check_non_empty_str(self, name, value):
        check_non_empty_str(name, value)

    @pytest.mark.parametrize(
        "name, num",
        [
            ("x", 0),
            ("x", 1.2324),
            ("x", ""),
            ("x", "  "),
        ],
    )
    def test_check_non_empty_str_error(self, name, num):
        with pytest.raises(Exception):
            check_non_empty_str(name, num)

    @pytest.mark.parametrize("value", ["job", "job-name_1", "job.name", "job.previous", "CON", "job.", "0job"])
    def test_check_job_name(self, value):
        check_job_name("name", value)

    @pytest.mark.parametrize(
        "value",
        [
            "",
            " ",
            ".",
            "..",
            "../job",
            "nested/job",
            "/tmp/job",
            r"nested\job",
            r"..\evil",
            "job name",
            "job\tname",
            " job",
            "job ",
            "job\n",
            "job\x00",
            "C:job",
            "-job",
            ".job",
            "job$",
        ],
    )
    def test_check_job_name_error(self, value):
        with pytest.raises(ValueError):
            check_job_name("name", value)

    def test_check_job_name_type_error(self):
        with pytest.raises(TypeError):
            check_job_name("name", None)

    @pytest.mark.parametrize(
        "var_name, candidate, base, default_policy, allow_none, output",
        [
            ("x", "red", ["red", "blue"], DefaultValuePolicy.ANY, True, "red"),
            ("x", " red  ", ["red", "blue"], DefaultValuePolicy.ANY, True, "red"),
            ("x", "", ["red", "blue"], DefaultValuePolicy.ANY, True, "red"),
            ("x", "", ["red", "blue"], DefaultValuePolicy.EMPTY, True, ""),
            ("x", None, ["red", "blue"], DefaultValuePolicy.ANY, True, ""),
            ("x", "@none", ["red", "blue"], DefaultValuePolicy.ANY, True, ""),
        ],
    )
    def test_validate_candidate(self, var_name, candidate, base, default_policy: str, allow_none, output):
        assert validate_candidate(var_name, candidate, base, default_policy, allow_none) == output

    @pytest.mark.parametrize(
        "var_name, candidate, base, default_policy, allow_none",
        [
            ("x", "red", ["red", "blue"], "bad", True),
            ("x", "Red", ["red", "blue"], "bad", True),
            ("x", 2, ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", "", ["red", "blue"], DefaultValuePolicy.DISALLOW, True),
            ("x", "", ["red", "blue"], DefaultValuePolicy.ALL, True),
            ("x", "yellow", ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", None, ["red", "blue"], DefaultValuePolicy.ANY, False),
            ("x", "@none", ["red", "blue"], DefaultValuePolicy.ANY, False),
            ("x", "@all", ["red", "blue"], DefaultValuePolicy.ANY, False),
        ],
    )
    def test_validate_candidate_error(self, var_name, candidate, base, default_policy, allow_none):
        with pytest.raises(ValueError):
            validate_candidate(var_name, candidate, base, default_policy, allow_none)

    @pytest.mark.parametrize(
        "var_name, candidates, base, default_policy, allow_none, output",
        [
            ("x", "red", ["red", "blue"], DefaultValuePolicy.ANY, True, ["red"]),
            ("x", [" red ", "blue", "red"], ["red", "blue", "green"], DefaultValuePolicy.ANY, True, ["red", "blue"]),
            ("x", "", ["red", "blue"], DefaultValuePolicy.ANY, True, ["red"]),
            ("x", "", ["red", "blue"], DefaultValuePolicy.ALL, True, ["red", "blue"]),
            ("x", "", ["red", "blue"], DefaultValuePolicy.EMPTY, True, []),
            ("x", "red", ["red", "blue"], DefaultValuePolicy.ANY, True, ["red"]),
            ("x", [], ["red", "blue"], DefaultValuePolicy.ANY, True, ["red"]),
            ("x", [], ["red", "blue"], DefaultValuePolicy.EMPTY, True, []),
            ("x", [], ["red", "blue"], DefaultValuePolicy.ALL, True, ["red", "blue"]),
            ("x", None, ["red", "blue"], DefaultValuePolicy.ANY, True, []),
            ("x", "@all", ["red", "blue"], DefaultValuePolicy.ANY, True, ["red", "blue"]),
            ("x", "@none", ["red", "blue"], DefaultValuePolicy.ANY, True, []),
        ],
    )
    def test_validate_candidates(self, var_name, candidates, base, default_policy, allow_none, output):
        assert validate_candidates(var_name, candidates, base, default_policy, allow_none) == output

    @pytest.mark.parametrize(
        "var_name, candidate, base, default_policy, allow_none",
        [
            ("x", "red", ["red", "blue"], "bad", True),
            ("x", "Red", ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", 2, ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", ["red", "green"], ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", ["Red"], ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", "", ["red", "blue"], DefaultValuePolicy.DISALLOW, True),
            ("x", [], ["red", "blue"], DefaultValuePolicy.DISALLOW, True),
            ("x", "yellow", ["red", "blue"], DefaultValuePolicy.ANY, True),
            ("x", None, ["red", "blue"], DefaultValuePolicy.ANY, False),
            ("x", "@none", ["red", "blue"], DefaultValuePolicy.ANY, False),
        ],
    )
    def test_validate_candidates_error(self, var_name, candidate, base, default_policy, allow_none):
        with pytest.raises(ValueError):
            validate_candidates(var_name, candidate, base, default_policy, allow_none)

    @pytest.mark.parametrize(
        "check, value",
        [
            (check_positive_int, True),
            (check_positive_int, False),
            (check_non_negative_int, True),
            (check_non_negative_int, False),
        ],
    )
    def test_integer_validators_reject_booleans(self, check, value):
        with pytest.raises(TypeError, match="must be an int"):
            check("count", value)

    def test_non_negative_int_accepts_zero(self):
        check_non_negative_int("count", 0)
