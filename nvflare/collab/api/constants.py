# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
class CollabMethodArgName:
    # defines optional args that a target's collaboration method can have
    CONTEXT = "context"


class ContextKey:
    RESULT = "result"


MAKE_CLIENT_APP_METHOD = "make_client_app"


# Runtime-only app properties shared by the site's Collab calls.
FL_CONTEXT_PROP = "__fl_context__"
EVENT_EMITTER_PROP = "__event_emitter__"
