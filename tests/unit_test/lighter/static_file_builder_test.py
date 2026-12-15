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

from nvflare.lighter.impl.static_file import StaticFileBuilder


class TestStaticFileBuilder:
    @pytest.mark.parametrize(
        "scheme",
        [("grpc"), ("http"), ("tcp")],
    )
    def test_scheme(self, scheme):
        builder = StaticFileBuilder(scheme=scheme)
        assert builder.scheme == scheme

    @pytest.mark.parametrize(
        "host_name, host_names, valid",
        [
            ("node7.cluster.example.com", ["*.cluster.example.com"], True),
            ("node7.cluster.example.com", "*.cluster.example.com", True),
            ("alias.example.com", ["*.cluster.example.com", "alias.example.com"], True),
            ("server.example.com", ["*.cluster.example.com"], True),  # the default host
            ("node7.other.example.com", ["*.cluster.example.com"], False),
            ("a.b.cluster.example.com", ["*.cluster.example.com"], False),
            ("node7.cluster.example.com", None, False),
        ],
    )
    def test_connect_host_is_validated_against_wildcard_host_names(self, host_name, host_names, valid):
        err = StaticFileBuilder._validate_host_name_against_listener(
            host_name=host_name,
            listener_name="server",
            listener_default_host="server.example.com",
            listener_available_host_names=host_names,
        )
        assert (err == "") is valid
