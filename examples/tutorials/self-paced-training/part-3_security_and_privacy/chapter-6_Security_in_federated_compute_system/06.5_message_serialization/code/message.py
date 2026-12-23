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

from nvflare.fuel.utils import fobs


class Count:
    def __init__(self, value):
        if type(value) is not int or value < 0:
            raise ValueError("Expected a nonnegative integer")
        self.value = value


class CountDecomposer(fobs.Decomposer):
    def supported_type(self):
        return Count

    def decompose(self, target, manager=None):
        return target.value

    def recompose(self, data, manager=None):
        return Count(data)
