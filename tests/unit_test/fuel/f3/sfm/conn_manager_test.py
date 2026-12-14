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

from unittest.mock import Mock

import pytest

from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.sfm.conn_manager import ConnManager


@pytest.mark.parametrize("pinned_peer_available", [True, False])
def test_pinned_message_never_moves_to_a_replacement_connection(pinned_peer_available):
    manager = ConnManager.__new__(ConnManager)
    manager.local_endpoint = Endpoint("server")
    manager.send_frame_stats = Mock()
    remote = Endpoint("admin-client")
    remote.state = EndpointState.READY
    original = Mock()
    replacement = Mock()
    connections = [replacement, original] if pinned_peer_available else [replacement]
    sfm_endpoint = Mock(endpoint=remote, connections=connections)
    sfm_endpoint.next_stream_id.return_value = 3
    sfm_endpoint.get_connection.return_value = replacement
    manager.sfm_endpoints = {remote.name: sfm_endpoint}

    if pinned_peer_available:
        manager.send_message(remote, 1, {}, b"reply", target_peer=original.conn)
        original.send_data.assert_called_once_with(1, 3, {}, b"reply")
    else:
        with pytest.raises(CommError) as error:
            manager.send_message(remote, 1, {}, b"reply", target_peer=original.conn)
        assert error.value.code == CommError.CLOSED
        original.send_data.assert_not_called()

    sfm_endpoint.get_connection.assert_not_called()
    replacement.send_data.assert_not_called()


def test_pinned_remote_message_cannot_use_loopback():
    manager = ConnManager.__new__(ConnManager)
    manager.local_endpoint = Endpoint("server")
    manager.send_loopback_message = Mock()

    with pytest.raises(CommError) as error:
        manager.send_message(manager.local_endpoint, 1, {}, b"reply", target_peer=object())

    assert error.value.code == CommError.CLOSED
    manager.send_loopback_message.assert_not_called()
