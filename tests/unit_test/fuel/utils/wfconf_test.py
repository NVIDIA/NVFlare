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

"""Tests for wfconf Configurator get_class_path and build_component (path/class_path behavior)."""

import os
import tempfile

import pytest

from nvflare.app_common.np.np_model_locator import NPModelLocator
from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.utils.json_scanner import JsonScanner
from nvflare.fuel.utils.wfconf import Configurator, _EnvUpdater, get_component_refs, resolve_var_refs


@pytest.fixture
def wfconf_configurator():
    """Create a Configurator instance with a minimal temp config file (required by __init__)."""
    fd, path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("{}")
        configurator = Configurator(
            app_root="/tmp",
            cmd_vars=None,
            env_config=None,
            wf_config_file_name=path,
            base_pkgs=["nvflare"],
            module_names=["api", "app_common", "app_opt", "fuel", "private", "utils"],
        )
        yield configurator
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


class TestWfconfGetClassPathAndBuildComponent:
    """Test path/class_path/name behavior in wfconf.Configurator (precedence: path → class_path → name)."""

    def test_build_component_path_only_backward_compat(self, wfconf_configurator):
        """Backward compat: config with only 'path' (no class_path) works as before."""
        config = {
            "path": "nvflare.app_common.np.np_model_locator.NPModelLocator",
            "args": {},
        }
        b = wfconf_configurator.build_component(config)
        assert isinstance(b, NPModelLocator)

    def test_get_class_path_with_path(self, wfconf_configurator):
        """get_class_path returns the value when 'path' is specified."""
        config = {"path": "nvflare.app_common.np.np_model_locator.NPModelLocator"}
        assert wfconf_configurator.get_class_path(config) == config["path"]

    def test_get_class_path_with_class_path(self, wfconf_configurator):
        """get_class_path returns the value when 'class_path' is specified (no path)."""
        config = {"class_path": "nvflare.app_common.np.np_model_locator.NPModelLocator"}
        assert wfconf_configurator.get_class_path(config) == config["class_path"]

    def test_get_class_path_path_takes_precedence_over_class_path(self, wfconf_configurator):
        """When both 'path' and 'class_path' are present, get_class_path uses 'path'."""
        config = {
            "path": "nvflare.app_common.np.np_model_locator.NPModelLocator",
            "class_path": "some.other.Class",
        }
        assert wfconf_configurator.get_class_path(config) == config["path"]

    def test_build_component_with_class_path(self, wfconf_configurator):
        """build_component works when config uses 'class_path' instead of 'path'."""
        config = {
            "class_path": "nvflare.app_common.np.np_model_locator.NPModelLocator",
            "args": {},
        }
        b = wfconf_configurator.build_component(config)
        assert isinstance(b, NPModelLocator)

    def test_build_component_path_takes_precedence_over_class_path(self, wfconf_configurator):
        """When both 'path' and 'class_path' are present, build_component uses 'path'."""
        config = {
            "path": "nvflare.app_common.np.np_model_locator.NPModelLocator",
            "class_path": "some.other.Class",
            "args": {},
        }
        b = wfconf_configurator.build_component(config)
        assert isinstance(b, NPModelLocator)

    def test_empty_path_raises_even_when_class_path_present(self, wfconf_configurator):
        """Empty 'path' is validated and raises ConfigError; we do not silently use class_path."""
        config = {
            "path": "",
            "class_path": "nvflare.app_common.np.np_model_locator.NPModelLocator",
            "args": {},
        }
        with pytest.raises(ConfigError, match="path spec must not be empty"):
            wfconf_configurator.build_component(config)

    def test_path_none_raises_not_silently_use_name(self, wfconf_configurator):
        """When 'path' is present but None, raise ConfigError; do not fall through to 'name'."""
        config = {"path": None, "name": "NPModelLocator"}
        with pytest.raises(ConfigError, match="path spec must be str but got"):
            wfconf_configurator.get_class_path(config)

    def test_path_none_raises_not_ignore_class_path(self, wfconf_configurator):
        """When 'path' is None and 'class_path' is valid, validate path first and raise for None."""
        config = {
            "path": None,
            "class_path": "nvflare.app_common.np.np_model_locator.NPModelLocator",
        }
        with pytest.raises(ConfigError, match="path spec must be str but got"):
            wfconf_configurator.get_class_path(config)


class TestGetComponentRefs:
    """Backward compat and class_path: get_component_refs accepts path, class_path, or name."""

    def test_get_component_refs_with_path(self):
        """Backward compat: path-only works as before."""
        component = {"path": "nvflare.some.Module#ref"}
        parts = get_component_refs(component)
        assert parts == ["nvflare.some.Module", "ref"]
        assert component["path"] == "nvflare.some.Module"

    def test_get_component_refs_with_class_path(self):
        """class_path-only works for variable refs."""
        component = {"class_path": "nvflare.other.Class#ref"}
        parts = get_component_refs(component)
        assert parts == ["nvflare.other.Class", "ref"]
        assert component["class_path"] == "nvflare.other.Class"

    def test_get_component_refs_with_name(self):
        """Backward compat: name-only works as before."""
        component = {"name": "ShortName#ref"}
        parts = get_component_refs(component)
        assert parts == ["ShortName", "ref"]
        assert component["name"] == "ShortName"

    def test_get_component_refs_path_takes_precedence(self):
        """When both path and class_path present, path is used (consistent with get_class_path)."""
        component = {"path": "path.Mod#ref", "class_path": "class_path.Mod"}
        parts = get_component_refs(component)
        assert parts == ["path.Mod", "ref"]
        assert component["path"] == "path.Mod"

    def test_get_component_refs_null_value_raises(self):
        """JSON null for path/class_path/name raises ConfigError (no AttributeError)."""
        for key in ("path", "class_path", "name"):
            component = {key: None}
            with pytest.raises(ConfigError, match="must be a non-null string"):
                get_component_refs(component)

    def test_get_component_refs_empty_string_raises(self):
        """Empty string for path/class_path/name raises ConfigError."""
        for key in ("path", "class_path", "name"):
            component = {key: ""}
            with pytest.raises(ConfigError, match="must not be empty"):
                get_component_refs(component)


def test_resolve_var_refs_preserves_secret_ref_while_expanding_system_var():
    config = {"script_args": "--site {SITE_NAME} --api-key ${secret:API_KEY}"}

    resolve_var_refs(JsonScanner(config), {"SITE_NAME": "site-1"})

    assert config["script_args"] == "--site site-1 --api-key ${secret:API_KEY}"


class TestVariableReferences:
    @pytest.mark.parametrize(
        "value",
        ['{"<pad>":0,"<unk>":1}', '{"a"}', "{1:2}", '{"a": "b"}', "{}"],
    )
    def test_brace_text_that_is_not_a_variable_name_stays_literal(self, value):
        assert _EnvUpdater({}).substitute(value) == value

    def test_variable_references_still_resolve(self):
        updater = _EnvUpdater({"ROOT_DIR": "/ws", "site.name": "site-1", "@d": {"x": "{n}"}})
        assert updater.substitute("{ROOT_DIR}") == "/ws"
        assert updater.substitute(" {site.name} ") == "site-1"
        assert updater.substitute("{@d:n=5}") == {"x": 5}

    def test_defined_variables_resolve_whatever_their_name(self):
        updater = _EnvUpdater({"2nd_rounds": 7, "époques": 3})
        assert updater.substitute("{2nd_rounds}") == 7
        assert updater.substitute("{époques}") == 3

    def test_undefined_parameterized_reference_still_raises(self):
        with pytest.raises(ConfigError):
            _EnvUpdater({}).substitute("{@missing:n=1}")

    @pytest.mark.parametrize("value", ["{@d :n=5}", "{ @d:n=5 }", "{@my def:n=1}", "{@2d:n=1}"])
    def test_mistyped_parameterized_reference_still_raises(self, value):
        with pytest.raises(ConfigError):
            _EnvUpdater({"@d": {"x": "{n}"}}).substitute(value)
