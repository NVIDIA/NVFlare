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

"""Validate a site-specific access token before the site accepts the job."""

import jwt

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey


class SiteAuth(FLComponent):
    def __init__(self, public_key, issuer, audience):
        super().__init__()
        self.public_key = public_key
        self.issuer = issuer
        self.audience = audience

    def handle_event(self, event_type, fl_ctx):
        if event_type != EventType.AUTHORIZE_COMMAND_CHECK:
            return
        if fl_ctx.get_prop(FLContextKey.COMMAND_NAME) not in ("check_resources", "submit_job"):
            return
        items = fl_ctx.get_prop(FLContextKey.SECURITY_ITEMS, {})
        token = items.get("access_token")
        if isinstance(token, str):
            try:
                claims = jwt.decode(
                    token,
                    self.public_key,
                    algorithms=["RS256"],
                    issuer=self.issuer,
                    audience=self.audience,
                    options={"require": ["exp", "sub", "iss", "aud"]},
                )
                scope = claims.get("scope")
                if isinstance(scope, str) and "run_job" in scope.split():
                    return
            except jwt.InvalidTokenError:
                pass

        fl_ctx.set_prop(FLContextKey.AUTHORIZATION_RESULT, False, sticky=False)
        fl_ctx.set_prop(FLContextKey.AUTHORIZATION_REASON, "Missing or invalid site permission", sticky=False)
