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

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.job_def import JobMetaKey


class JobPolicy(FLComponent):
    def handle_event(self, event_type, fl_ctx):
        if event_type != EventType.AUTHORIZE_COMMAND_CHECK:
            return
        if fl_ctx.get_prop(FLContextKey.COMMAND_NAME) not in ("check_resources", "submit_job"):
            return

        items = fl_ctx.get_prop(FLContextKey.SECURITY_ITEMS, {})
        meta = items.get(FLContextKey.JOB_META, {})
        # A name illustrates the decision point. It does not establish job provenance.
        if meta.get(JobMetaKey.JOB_NAME) != "FL-Demo-Job1":
            fl_ctx.set_prop(FLContextKey.AUTHORIZATION_RESULT, False, sticky=False)
            fl_ctx.set_prop(FLContextKey.AUTHORIZATION_REASON, "Job name outside this lab's allow list", sticky=False)
