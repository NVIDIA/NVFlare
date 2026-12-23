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

from nvflare.app_common.psi.psi_spec import PSI


class LocalIDs(PSI):
    """Provide unique, normalized strings for one site."""

    def __init__(self):
        super().__init__(psi_writer_id="psi_writer")

    def load_items(self):
        # These invented IDs are public. In a deployment read only this site's records.
        start = {"site-1": 101, "site-2": 102}[self.fl_ctx.get_identity_name()]
        return [f"item-{n}" for n in range(start, start + 5)]
