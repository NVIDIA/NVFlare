# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import json
import os
from argparse import Namespace
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvflare.fuel.utils import config_service
from nvflare.fuel.utils.config_service import ConfigService


class TestConfigService:
    def test_refresh_config_path_keeps_registered_state(self, tmp_path, monkeypatch):
        previous = tmp_path / "previous"
        site_local = tmp_path / "local"
        previous.mkdir()
        site_local.mkdir()
        for name, value in (
            ("_sections", {}),
            ("_config_path", []),
            ("_cmd_args", None),
            ("_var_dict", None),
            ("_var_values", {}),
        ):
            monkeypatch.setattr(ConfigService, name, value)

        ConfigService.initialize(
            section_files={},
            config_path=[str(previous)],
            parsed_args=Namespace(command_option="command"),
            var_dict={"custom_option": "override"},
        )
        ConfigService.add_section("existing", {"marker": "kept"})
        assert ConfigService.get_int_var("max_message_size", default=1024) == 1024

        ConfigService.refresh_config_path([str(site_local), str(previous)])

        assert ConfigService._config_path == [str(site_local), str(previous)]
        assert ConfigService.get_section("existing") == {"marker": "kept"}
        assert ConfigService.get_str_var("command_option") == "command"
        assert ConfigService.get_str_var("custom_option") == "override"
        assert ConfigService.get_int_var("max_message_size", conf={"max_message_size": 2048}) == 2048

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{"x1": 1}, "x1", 1],
            [{"x1": 2.5}, "x1", 2],
            [{"x1": "100"}, "x1", 100],
        ],
    )
    def test_get_int(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_int_var(var_name, conf=config)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{}, "x1", 100],
        ],
    )
    def test_get_int_default(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_int_var(var_name, conf=config, default=value)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name",
        [
            [{"x1": "abc"}, "x1"],
        ],
    )
    def test_get_int_error(self, config, var_name):
        ConfigService.reset()
        with pytest.raises(ValueError):
            ConfigService.get_int_var(var_name, conf=config)

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{"x1": 1}, "x1", 1.0],
            [{"x1": 2.4}, "x1", 2.4],
            [{"x1": "100.5"}, "x1", 100.5],
        ],
    )
    def test_get_float(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_float_var(var_name, conf=config)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{}, "x1", 100.0],
        ],
    )
    def test_get_float_default(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_float_var(var_name, conf=config, default=value)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name",
        [
            [{"x1": "abc"}, "x1"],
        ],
    )
    def test_get_float_error(self, config, var_name):
        ConfigService.reset()
        with pytest.raises(ValueError):
            ConfigService.get_float_var(var_name, conf=config)

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{"x1": 1}, "x1", "1"],
            [{"x1": "test"}, "x1", "test"],
            [{"x1": 100.5}, "x1", "100.5"],
        ],
    )
    def test_get_str(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_str_var(var_name, conf=config)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{}, "x1", "test"],
        ],
    )
    def test_get_str_default(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_str_var(var_name, conf=config, default=value)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{"x1": {"a": 1, "b": 2}}, "x1", {"a": 1, "b": 2}],
            [{"x2": '{"a": 1, "b": 2}'}, "x2", {"a": 1, "b": 2}],
        ],
    )
    def test_get_dict(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_dict_var(var_name, conf=config)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{}, "x1", {"a": 1, "b": 2}],
            [{}, "x1", None],
        ],
    )
    def test_get_dict_default(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_dict_var(var_name, conf=config, default=value)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name",
        [
            [{"x1": "abc"}, "x1"],
            [{"x1": 1}, "x1"],
            [{"x1": True}, "x1"],
        ],
    )
    def test_get_dict_error(self, config, var_name):
        ConfigService.reset()
        with pytest.raises(ValueError):
            ConfigService.get_dict_var(var_name, conf=config)

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{"x": 1}, "x", True],
            [{"x": -2}, "x", True],
            [{"x": 0}, "x", False],
            [{"x": "y"}, "x", True],
            [{"x": "Y"}, "x", True],
            [{"x": "yes"}, "x", True],
            [{"x": "Yes"}, "x", True],
            [{"x": "t"}, "x", True],
            [{"x": "true"}, "x", True],
            [{"x": "True"}, "x", True],
            [{"x": "y"}, "x", True],
            [{"x": "1"}, "x", True],
            [{"x": "f"}, "x", False],
            [{"x": "false"}, "x", False],
            [{"x": "anythingelse"}, "x", False],
        ],
    )
    def test_get_bool(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_bool_var(var_name, conf=config)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{}, "x1", True],
            [{}, "x1", False],
            [{}, "x1", None],
        ],
    )
    def test_get_bool_default(self, config, var_name, value):
        ConfigService.reset()
        v = ConfigService.get_bool_var(var_name, conf=config, default=value)
        assert v == value

    @pytest.mark.parametrize(
        "config, var_name",
        [
            [{"x1": 3.45}, "x1"],
            [{"x1": []}, "x1"],
            [{"x1": {}}, "x1"],
        ],
    )
    def test_get_bool_error(self, config, var_name):
        ConfigService.reset()
        with pytest.raises(ValueError):
            ConfigService.get_bool_var(var_name, conf=config)

    @pytest.mark.parametrize(
        "config, var_name, value",
        [
            [{}, "x", 1],
            [{}, "x", 2],
            [{}, "x", 100],
        ],
    )
    def test_get_int_from_env(self, config, var_name, value):
        ConfigService.reset()
        env = os.environ
        env_var_name = f"NVFLARE_{var_name}".upper()
        env[env_var_name] = str(value)
        v = ConfigService.get_int_var(var_name, conf=config)
        assert v == value


class TestConfigPrecedence:
    @pytest.fixture(autouse=True)
    def isolate_config(self, monkeypatch):
        for name, value in (
            ("_sections", {}),
            ("_config_path", []),
            ("_cmd_args", None),
            ("_var_dict", None),
            ("_var_values", {}),
        ):
            monkeypatch.setattr(ConfigService, name, value)
        monkeypatch.delenv("NVFLARE_PRECEDENCE_TEST", raising=False)

    @pytest.mark.parametrize("early_read", [False, True])
    @pytest.mark.parametrize("presence", range(32))
    @pytest.mark.parametrize("source_form", ["dict", "section", "list"])
    @pytest.mark.parametrize(
        "getter, values",
        [
            ("get_int_var", [10, 20, 30, 40, 50]),
            ("get_float_var", [1.1, 2.2, 3.3, 4.4, 5.5]),
            ("get_bool_var", [True, False, True, False, True]),
            ("get_str_var", ["args", "set", "config", "env", "default"]),
            ("get_dict_var", [{"source": source} for source in ["args", "set", "config", "env", "default"]]),
        ],
    )
    def test_all_source_presence_combinations(
        self, tmp_path, monkeypatch, early_read, presence, source_form, getter, values
    ):
        # Five source-presence bits, five converters, three config forms and two read histories: 960 cases.
        name = "precedence_test"
        if early_read:
            assert ConfigService.get_int_var(name, default=99) == 99
        args = Namespace(**{name: values[0]}) if presence & 1 else Namespace()
        overrides = {name: values[1]} if presence & 2 else {}
        config = {name: values[2]} if presence & 4 else {}
        if presence & 8:
            value = values[3]
            monkeypatch.setenv(
                "NVFLARE_PRECEDENCE_TEST", json.dumps(value) if isinstance(value, (bool, dict)) else str(value)
            )
        default = values[4] if presence & 16 else None
        if source_form == "section":
            ConfigService.add_section("primary", config)
            config = "primary"
        elif source_form == "list":
            config = ["absent_section", {}, config]
        ConfigService.initialize({}, [str(tmp_path)], parsed_args=args, var_dict=overrides)

        expected = next((value for rank, value in enumerate(values) if presence & (1 << rank)), None)
        observed = getattr(ConfigService, getter)(name, config, default=default)
        assert observed == expected
        assert type(observed) is type(expected)

    @pytest.mark.parametrize("order", list(permutations(["int", "float", "str", "bool"])))
    def test_getter_order_does_not_change_values_or_types(self, order):
        expected = {"int": 7, "float": 7.0, "str": "7", "bool": False}
        # Numeric strings other than the documented true spellings convert to false.
        for kind in order:
            observed = getattr(ConfigService, "get_" + kind + "_var")("precedence_test", {"precedence_test": "7"})
            assert observed == expected[kind]
            assert type(observed) is type(expected[kind])

    @pytest.mark.parametrize("source", ["args", "set", "config", "env"])
    @pytest.mark.parametrize(
        "getter, value, fallback",
        [
            ("get_int_var", 0, 9),
            ("get_float_var", 0.0, 9.0),
            ("get_bool_var", False, True),
            ("get_str_var", "", "fallback"),
            ("get_dict_var", {}, {"fallback": True}),
        ],
    )
    def test_falsy_values_are_not_missing(self, tmp_path, monkeypatch, source, getter, value, fallback):
        rank = ["args", "set", "config", "env"].index(source)
        name = "precedence_test"
        args = Namespace(**{name: value}) if rank == 0 else Namespace()
        overrides = {name: value if rank == 1 else fallback} if rank <= 1 else {}
        config = {name: value if rank == 2 else fallback} if rank <= 2 else {}
        env = value if rank == 3 else fallback
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", json.dumps(env) if isinstance(env, (bool, dict)) else str(env))
        ConfigService.initialize({}, [str(tmp_path)], parsed_args=args, var_dict=overrides)
        observed = getattr(ConfigService, getter)(name, config, default=fallback)
        assert observed == value
        assert type(observed) is type(value)

    @pytest.mark.parametrize("source, expected", [("args", 50), ("set", 50), ("config", 40)])
    def test_none_semantics_are_explicit(self, tmp_path, monkeypatch, source, expected):
        name = "precedence_test"
        args = Namespace(**{name: None}) if source == "args" else Namespace()
        overrides = {name: None} if source == "set" else {name: 20} if source == "args" else {}
        config = {name: None} if source == "config" else {name: 30}
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", "40")
        ConfigService.initialize({}, [str(tmp_path)], parsed_args=args, var_dict=overrides)
        assert ConfigService.get_int_var(name, config, default=50) == expected

    @pytest.mark.parametrize("form", ["dict", "section", "mixed"])
    def test_every_three_source_permutation_uses_the_first_source(self, monkeypatch, form):
        name = "precedence_test"
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", "40")
        sources = []
        for index, value in enumerate([10, 20, 30]):
            section = "source_" + str(index)
            data = {name: value}
            ConfigService.add_section(section, data)
            sources.append(section if form == "section" or form == "mixed" and index == 1 else data)
        for order in permutations(range(3)):
            assert (
                ConfigService.get_int_var(name, [sources[index] for index in order], default=50)
                == [10, 20, 30][order[0]]
            )

    def test_null_config_source_continues_to_next_source_before_environment(self, monkeypatch):
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", "40")
        ConfigService.add_section("null_value", {"precedence_test": None})
        assert ConfigService.get_int_var("precedence_test", ["null_value", {"precedence_test": 30}], default=50) == 30

    @pytest.mark.parametrize("getter", ["get_int_var", "get_float_var", "get_dict_var"])
    @pytest.mark.parametrize("source", ["args", "set", "config", "env"])
    def test_conversion_error_does_not_fall_through(self, tmp_path, monkeypatch, getter, source):
        name = "precedence_test"
        args = Namespace(**{name: "invalid"}) if source == "args" else Namespace()
        overrides = {name: "invalid"} if source == "set" else {}
        config = {name: "invalid"} if source == "config" else {}
        fallback = {"valid": True} if getter == "get_dict_var" else 50
        env = json.dumps(fallback) if getter == "get_dict_var" else "42"
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", "invalid" if source == "env" else env)
        ConfigService.initialize({}, [str(tmp_path)], parsed_args=args, var_dict=overrides)
        with pytest.raises(ValueError):
            getattr(ConfigService, getter)(name, config, default=fallback)

    def test_environment_updates_and_removal_are_observed(self, monkeypatch):
        name = "precedence_test"
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", "40")
        assert ConfigService.get_int_var(name, default=50) == 40
        monkeypatch.setenv("NVFLARE_PRECEDENCE_TEST", "41")
        assert ConfigService.get_int_var(name, default=50) == 41
        assert ConfigService.get_int_var(name, {name: 30}, default=50) == 30
        monkeypatch.delenv("NVFLARE_PRECEDENCE_TEST")
        assert ConfigService.get_int_var(name, default=50) == 50

    def test_each_lookup_uses_its_requested_sources_and_default(self):
        name = "precedence_test"
        first, second = {name: 7}, {name: 42}
        assert ConfigService.get_int_var(name, [first, second]) == 7
        assert ConfigService.get_int_var(name, [second, first]) == 42
        assert ConfigService.get_int_var(name, default=5) == 5

    def test_added_and_replaced_sections_take_effect(self):
        name = "precedence_test"
        assert ConfigService.get_int_var(name, "section", default=5) == 5
        ConfigService.add_section("section", {name: 7})
        assert ConfigService.get_int_var(name, "section") == 7
        ConfigService.add_section("section", {name: 42})
        assert ConfigService.get_int_var(name, "section") == 42
        ConfigService.add_section("section", {name: 99}, overwrite_existing=False)
        assert ConfigService.get_int_var(name, "section") == 42
        assert ConfigService.get_var_values()[name] == 42

    @pytest.mark.parametrize("getter, expected", [("get_float_var", 7.0), ("get_str_var", "7"), ("get_bool_var", True)])
    def test_each_getter_converts_its_value(self, getter, expected):
        config = {"precedence_test": 7}
        assert ConfigService.get_int_var("precedence_test", config) == 7
        value = getattr(ConfigService, getter)("precedence_test", config)
        assert value == expected
        assert type(value) is type(expected)

    def test_dict_getter_converts_after_string_getter(self):
        config = {"precedence_test": '{"workers": 3}'}
        assert ConfigService.get_str_var("precedence_test", config) == config["precedence_test"]
        assert ConfigService.get_dict_var("precedence_test", config) == {"workers": 3}


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")


class TestLoadConfigDict:
    def test_json_default_is_a_file_fallback_not_a_key_fallback(self, tmp_path, monkeypatch):
        _write(tmp_path / "x.json", {})
        _write(tmp_path / "x.json.default", {"precedence_file_test": 20})
        monkeypatch.setenv("NVFLARE_PRECEDENCE_FILE_TEST", "40")
        for name, value in (("_cmd_args", None), ("_var_dict", None), ("_var_values", {})):
            monkeypatch.setattr(ConfigService, name, value)
        config = ConfigService.load_config_dict("x.json", [str(tmp_path)])
        assert config == {}
        assert ConfigService.get_int_var("precedence_file_test", config, default=50) == 40

    @pytest.mark.parametrize("presence", range(16))
    @pytest.mark.parametrize("job_file", [False, True])
    def test_all_site_file_presence_combinations(self, tmp_path, presence, job_file):
        local, startup = tmp_path / "local", tmp_path / "startup"
        local.mkdir()
        startup.mkdir()
        paths = [local / "x.json", local / "x.json.default", startup / "x.json", startup / "x.json.default"]
        for rank, path in enumerate(paths):
            if presence & (1 << rank):
                _write(path, {"source": rank})
        if job_file:
            _write(tmp_path / "job" / "x.json", {"source": "job"})
        expected = next(({"source": rank} for rank in range(4) if presence & (1 << rank)), None)
        assert ConfigService.load_config_dict("x.json", [str(local), str(startup)], raise_exception=False) == expected

    @pytest.mark.parametrize("order", [("zeta", "alpha"), ("alpha", "zeta")])
    @pytest.mark.parametrize("at_root", [False, True])
    def test_duplicate_filenames_have_stable_traversal_order(self, tmp_path, monkeypatch, order, at_root):
        for name in order:
            _write(tmp_path / name / "x.json", {"source": name})
        if at_root:
            _write(tmp_path / "x.json", {"source": "root"})

        def walk(path):
            children = list(order)
            yield str(path), children, ["x.json"] if at_root else []
            for child in children:
                yield str(Path(path) / child), [], ["x.json"]

        monkeypatch.setattr(config_service, "os", SimpleNamespace(**{**vars(os), "walk": walk}))
        assert ConfigService.load_config_dict("x.json", [str(tmp_path)]) == {"source": "root" if at_root else "alpha"}

    def test_only_json_extensions_in_priority_order(self):
        assert ConfigService.CONFIG_EXTENSIONS == (".json", ".json.default")

    def test_json_preferred_over_default_in_same_dir(self, tmp_path):
        _write(tmp_path / "x.json.default", {"v": "default"})
        _write(tmp_path / "x.json", {"v": "json"})

        assert ConfigService.load_config_dict("x.json.default", [str(tmp_path)]) == {"v": "json"}

    def test_nested_json_preferred_over_top_level_default(self, tmp_path):
        _write(tmp_path / "x.json.default", "{not json")
        _write(tmp_path / "nested" / "x.json", {"v": "nested"})

        assert ConfigService.load_config_dict("x.json", [str(tmp_path)]) == {"v": "nested"}

    def test_default_used_when_no_json(self, tmp_path):
        _write(tmp_path / "x.json.default", {"v": "default"})

        assert ConfigService.load_config_dict("x.json", [str(tmp_path)]) == {"v": "default"}

    def test_search_dirs_searched_in_order(self, tmp_path):
        _write(tmp_path / "a" / "x.json.default", {"v": "a"})
        _write(tmp_path / "b" / "x.json", {"v": "b"})

        assert ConfigService.load_config_dict("x.json", [str(tmp_path / "a"), str(tmp_path / "b")]) == {"v": "a"}

    def test_defaults_to_parent_dir_of_file_path(self, tmp_path):
        _write(tmp_path / "nested" / "x.json.default", {"v": 1})

        assert ConfigService.load_config_dict(str(tmp_path / "x.json")) == {"v": 1}
        assert ConfigService.load_config_dict(str(tmp_path / "x")) == {"v": 1}

    def test_hocon_and_yaml_files_are_ignored(self, tmp_path):
        _write(tmp_path / "x.conf", "v = 1")
        _write(tmp_path / "x.yml", "v: 1")

        assert ConfigService.load_config_dict("x.json", [str(tmp_path)], raise_exception=False) is None
        with pytest.raises(FileNotFoundError, match=r"x\[\.json\|\.json\.default\]"):
            ConfigService.load_config_dict("x.json", [str(tmp_path)])

    def test_malformed_config_raises(self, tmp_path):
        _write(tmp_path / "x.json", "{not json")

        with pytest.raises(json.JSONDecodeError):
            ConfigService.load_config_dict("x.json", [str(tmp_path)], raise_exception=False)

    def test_load_configuration_searches_config_path(self, tmp_path, monkeypatch):
        _write(tmp_path / "site" / "x.json", {"v": "site"})
        monkeypatch.setattr(ConfigService, "_config_path", [str(tmp_path)])

        assert ConfigService.load_configuration("x.json") == {"v": "site"}
        assert ConfigService.load_configuration("missing.json") is None
