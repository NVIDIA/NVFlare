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

"""Exercise the access check locally with disposable credentials, without a running identity provider."""

import time

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from site_auth import SiteAuth

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext


def main():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    issuer = "https://issuer.example/realms/training"
    handler = SiteAuth(key.public_key(), issuer, "site_a")
    claims = {"sub": "researcher", "iss": issuer, "aud": "site_a", "exp": int(time.time()) + 300, "scope": "run_job"}
    cases = {
        "valid": {},
        "wrong audience": {"aud": "site_b"},
        "expired": {"exp": 1},
        "missing permission": {"scope": "read"},
    }
    for label, changes in cases.items():
        token = jwt.encode({**claims, **changes}, key, algorithm="RS256")
        for command in ("check_resources", "submit_job"):
            ctx = FLContext()
            ctx.set_prop(FLContextKey.COMMAND_NAME, command)
            ctx.set_prop(FLContextKey.SECURITY_ITEMS, {"access_token": token}, private=True, sticky=False)
            handler.handle_event(EventType.AUTHORIZE_COMMAND_CHECK, ctx)
            print(label, command, ctx.get_prop(FLContextKey.AUTHORIZATION_REASON, "no veto"))


if __name__ == "__main__":
    main()
