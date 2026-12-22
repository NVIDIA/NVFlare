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

from nvflare.tool.notebook import pi_sign_in


@pytest.fixture
def login(monkeypatch, tmp_path):
    pytest.importorskip("ipywidgets")
    sign_in = Mock()
    monkeypatch.setattr(pi_sign_in, "pi_login_options", Mock(return_value=(["trusted"], sign_in)))
    return pi_sign_in.pi_sign_in_panel("course", tmp_path), sign_in


def test_reuse_requires_explicit_selection_and_click(login):
    panel, sign_in = login
    _, row, status = panel.children
    source, reuse, _, cancel = row.children
    assert reuse.disabled and source.value is None
    source.value = "trusted"
    assert not reuse.disabled
    sign_in.assert_not_called()
    reuse.click()
    reuse.click()
    sign_in.assert_called_once_with(from_sandbox="trusted")
    assert panel.children == (status,) and "Run with Pi" in status.value


@pytest.mark.parametrize("action", ["submit", "cancel", "failure"])
def test_masked_input_is_not_echoed_and_clears_after_action(login, action):
    panel, sign_in = login
    _, row, status = panel.children
    row.children[2].click()
    key, submit, cancel = row.children
    assert not key.continuous_update and not key.trait_metadata("value", "echo_update")
    submit.click()
    sign_in.assert_not_called()
    key.set_state({"value": "test-key"})
    assert key.get_state()["value"] == "" and "test-key" not in repr(key)
    if action == "cancel":
        cancel.click()
        sign_in.assert_not_called()
        assert "cancelled" in status.value
    else:
        if action == "failure":
            sign_in.side_effect = RuntimeError("Check Docker")
        submit.click()
        sign_in.assert_called_once_with(key="test-key")
        if action == "failure":
            assert "Check Docker" in status.value and not submit.disabled
    assert key.value == "" and "test-key" not in status.value
