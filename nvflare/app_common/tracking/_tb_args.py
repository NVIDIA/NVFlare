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

"""Argument compatibility helpers for the TensorBoard writer facades."""

from decimal import Decimal
from numbers import Real
from typing import Any, Optional, TypeAlias, Union

import numpy as np

# Include concrete scalar types for static checkers alongside runtime Real subclasses.
WallTime: TypeAlias = Union[float, Real, Decimal, np.integer[Any], np.floating[Any]]

# Typed defaults stay public input types while this sentinel tracks omitted arguments.
UNSET: Any = object()


def resolve_argument(value, name: str, alias: str, kwargs: dict):
    """Resolve a required argument while preserving its legacy FLARE keyword."""
    if alias in kwargs:
        if value is not UNSET:
            raise TypeError(f"Cannot provide both '{name}' and its legacy alias '{alias}'")
        value = kwargs.pop(alias)
    if value is UNSET:
        raise TypeError(f"Missing required argument: '{name}'")
    return value


def normalize_scalar_options(
    walltime: Optional[WallTime] = UNSET, new_style: bool = UNSET, double_precision: bool = UNSET
) -> dict:
    """Normalize supplied scalar options, preserving explicit None/False and omitting unset options."""
    options = {}
    if walltime is not UNSET:
        if walltime is not None and (isinstance(walltime, bool) or not isinstance(walltime, (Real, Decimal))):
            raise TypeError(f"Expect walltime to be a real numeric scalar, but got {type(walltime)}")
        options["walltime"] = None if walltime is None else float(walltime)
    for name, value in (("new_style", new_style), ("double_precision", double_precision)):
        if value is UNSET:
            continue
        if not isinstance(value, bool):
            raise TypeError(f"Expect {name} to be a bool, but got {type(value)}")
        options[name] = value
    return options
