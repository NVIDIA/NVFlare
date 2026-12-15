# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

from nvflare.lighter.constants import PropKey
from nvflare.lighter.entity import Participant


class TestParticipant:
    @pytest.mark.parametrize(
        "type,invalid_name",
        [
            ("server", "server_"),
            ("server", "server@"),
            ("server", "-server"),
            ("client", "client!"),
            ("client", "client@"),
            ("admin", "admin"),
            ("admin", "admin@example_1.com"),
            ("overseer", "overseer_"),
        ],
    )
    def test_invalid_name(self, type, invalid_name):
        with pytest.raises(ValueError):
            _ = Participant(name=invalid_name, org="org", type=type)

    @pytest.mark.parametrize(
        "invalid_org",
        [("org-"), ("org@"), ("org!"), ("org~")],
    )
    def test_invalid_org(self, invalid_org):
        with pytest.raises(ValueError):
            _ = Participant(name="server", type="server", org=invalid_org)

    @pytest.mark.parametrize(
        "invalid_type",
        [("type@"), ("type!"), ("type~")],
    )
    def test_invalid_type(self, invalid_type):
        with pytest.raises(ValueError):
            _ = Participant(name="server", type=invalid_type, org="org")

    @pytest.mark.parametrize(
        "host_names",
        [
            ["*.example.com"],
            ["server.example.com", "*.my-namespace.svc.cluster.local", "10.1.2.3"],
            "*.example.com",
        ],
    )
    def test_server_host_names_accept_wildcards(self, host_names):
        server = Participant(
            name="server.example.com", org="org", type="server", props={PropKey.HOST_NAMES: host_names}
        )
        assert server.get_prop(PropKey.HOST_NAMES) == host_names

    @pytest.mark.parametrize(
        "host_name",
        [
            "*",
            "*.com",  # TLS clients need two or more labels after the wildcard
            "a.*.example.com",
            "foo*.example.com",
            "*example.com",
            "*.*.example.com",
            "*.10.0.0.1",
        ],
    )
    def test_server_host_names_reject_wildcards_that_tls_clients_do_not_match(self, host_name):
        with pytest.raises(ValueError, match="wildcard host name"):
            Participant(name="server.example.com", org="org", type="server", props={PropKey.HOST_NAMES: [host_name]})

    def test_listening_host_names_accept_wildcards(self):
        listening_host = {
            PropKey.DEFAULT_HOST: "node1.cluster.example.com",
            PropKey.HOST_NAMES: ["*.cluster.example.com"],
            PropKey.PORT: 8102,
        }
        client = Participant(name="site-1", org="org", type="client", props={PropKey.LISTENING_HOST: listening_host})
        assert client.get_listening_host().host_names == ["*.cluster.example.com"]

    @pytest.mark.parametrize(
        "props",
        [
            {PropKey.DEFAULT_HOST: "*.example.com"},
            {PropKey.CONNECT_TO: {PropKey.HOST: "*.example.com"}},
            {PropKey.LISTENING_HOST: {PropKey.DEFAULT_HOST: "*.example.com"}},
        ],
    )
    def test_a_wildcard_is_not_a_host_to_connect_to(self, props):
        with pytest.raises(ValueError, match="bad value"):
            Participant(name="site-1", org="org", type="client", props=props)
