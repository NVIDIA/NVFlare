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
        ],
    )
    def test_invalid_name(self, type, invalid_name):
        with pytest.raises(ValueError):
            _ = Participant(name=invalid_name, org="org", type=type)

    def test_admin_cert_provider_allows_kit_name(self):
        participant = Participant(
            name="sso-admin-kit",
            org=None,
            type="admin",
            props={
                "admin_cert_provider": {
                    "provider": "step_ca",
                    "provider_config": {
                        "ca_url": "https://step-ca.example.com",
                        "provisioner": "nvflare-admin-oidc",
                    },
                },
            },
        )

        assert participant.name == "sso-admin-kit"
        assert not participant.org

    @pytest.mark.parametrize(
        "props,org,match",
        [
            ({"role": "project_admin", "admin_cert_provider": {"provider": "step_ca"}}, None, "must not define role"),
            ({"admin_cert_provider": {"provider": "step_ca"}}, "org", "must not define org"),
            ({"external_cert": True, "role": "project_admin"}, None, "must not define role"),
            ({"external_cert": True}, "org", "must not define org"),
        ],
    )
    def test_external_admin_rejects_project_time_identity(self, props, org, match):
        with pytest.raises(ValueError, match=match):
            _ = Participant(name="admin@example.com", org=org, type="admin", props=props)

    @pytest.mark.parametrize("external_cert", [False, True])
    def test_file_based_admin_rejects_non_email_name(self, external_cert):
        props = {"external_cert": True} if external_cert else {"role": "project_admin"}
        with pytest.raises(ValueError, match="ill-formatted"):
            Participant(name="automation", org=None if external_cert else "org", type="admin", props=props)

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

    def test_external_cert_must_be_bool(self):
        with pytest.raises(ValueError, match="external_cert.*must be bool"):
            Participant(name="server", type="server", org="org", props={PropKey.EXTERNAL_CERT: "true"})

    def test_external_cert_rejects_unsupported_participant_type(self):
        with pytest.raises(ValueError, match="external_cert is supported only for server, client, relay and admin"):
            Participant(name="other", type="other", org="org", props={PropKey.EXTERNAL_CERT: True})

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
