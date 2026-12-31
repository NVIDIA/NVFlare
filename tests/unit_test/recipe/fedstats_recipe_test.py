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

import json
from unittest.mock import Mock, patch

import pytest

from nvflare.app_common.abstract.statistics_spec import Statistics
from nvflare.app_common.executors.statistics.statistics_executor import StatisticsExecutor
from nvflare.app_common.workflows.statistics_controller import StatisticsController
from nvflare.fuel.utils.secret_utils import PotentialSecretWarning, UnsupportedSecretRefWarning
from nvflare.recipe import secret_ref
from nvflare.recipe.fedstats import FedStatsRecipe


class SampleStatistics(Statistics):
    def features(self):
        return {}

    def count(self, dataset_name, feature_name):
        return 0


def _recipe(generator, **kwargs):
    return FedStatsRecipe(
        name="stats",
        stats_output_path="stats.json",
        sites=["site-1", "site-2"],
        statistic_configs={"count": {}},
        stats_generator=generator,
        **kwargs,
    )


@pytest.mark.parametrize("options, expected", [({}, 4), ({"precision": 0}, 0), ({"precision": 6}, 6)])
def test_fedstats_exports_same_precision_for_server_and_every_client(tmp_path, options, expected):
    _recipe(SampleStatistics(), **options)._job.export_job(str(tmp_path))
    server = tmp_path / "stats/app_server/config/config_fed_server.json"
    workflow = json.loads(server.read_text())["workflows"][0]
    assert StatisticsController(**workflow["args"]).precision == expected
    for site in ("site-1", "site-2"):
        client = tmp_path / f"stats/app_{site}/config/config_fed_client.json"
        executor = json.loads(client.read_text())["executors"][0]["executor"]
        assert StatisticsExecutor(**executor["args"]).precision == expected


@pytest.mark.parametrize("precision, error", [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_fedstats_rejects_invalid_precision(precision, error):
    with pytest.raises(error, match="precision must"):
        _recipe(SampleStatistics(), precision=precision)


@pytest.mark.parametrize(
    "generator",
    [
        {"path": "client.ImageIntensityStatistics", "args": {"data_root_dir": "data"}},
        "client.ImageIntensityStatistics",
        SampleStatistics,
        None,
    ],
    ids=["config-dict", "class-path", "class", "none"],
)
def test_fedstats_rejects_invalid_generator_at_construction(generator):
    with pytest.raises(TypeError, match="stats_generator must be a Statistics instance"):
        _recipe(generator)


@pytest.mark.parametrize("registration", ["instance", "direct", "deferred", "after_setup"])
def test_fedstats_registers_generator_for_each_client(registration, tmp_path):
    generator = SampleStatistics()

    class Registration:
        def add_to_fed_job(self, job, ctx):
            if registration == "deferred":
                return job.as_id(generator)
            if registration == "after_setup":
                return "custom_generator"
            return job.add_component("custom_generator", generator, ctx)

    job = _recipe(generator if registration == "instance" else Registration())._job
    if registration == "after_setup":
        for site in ["site-1", "site-2"]:
            job.to(generator, site, id="custom_generator")

    job.export_job(str(tmp_path))
    for site in ["site-1", "site-2"]:
        config = job._deploy_map[site].app_config
        context = Mock()
        context.get_engine.return_value.get_component.side_effect = config.components.get
        assert config.executors[0].executor.get_task_handler(context).stats_generator is generator


def test_fedstats_rejects_non_string_id_during_setup():
    class Registration:
        def add_to_fed_job(self, job, ctx):
            return None

    with pytest.raises(ValueError, match="stats_generator.*site-1"):
        _recipe(Registration())


@pytest.mark.parametrize("operation", ["export_job", "simulator_run"])
@pytest.mark.parametrize("invalid_id", ["missing", "wrong_type"])
def test_fedstats_rejects_invalid_registration_on_second_site(invalid_id, operation, tmp_path):
    class Registration:
        def add_to_fed_job(self, job, ctx):
            if ctx.target == "site-2":
                if invalid_id == "wrong_type":
                    return job.add_component("wrong_type", object(), ctx)
                return invalid_id
            return job.add_component("custom_generator", SampleStatistics(), ctx)

    job = _recipe(Registration())._job
    with patch.object(job.job, "simulator_run") as run, patch.object(job.job, "generate_job_config") as export:
        with pytest.raises(ValueError, match="stats_generator.*site-2"):
            getattr(job, operation)(str(tmp_path))
        run.assert_not_called()
        export.assert_not_called()


def test_fedstats_warns_for_secret_like_statistic_config():
    with patch("nvflare.recipe.fedstats.StatsJob") as stats_job_cls:
        with pytest.warns(PotentialSecretWarning, match="statistic_configs"):
            recipe = FedStatsRecipe(
                name="stats",
                stats_output_path="stats.json",
                sites=["site-1"],
                statistic_configs={"password": "hunter22x"},
                stats_generator=Mock(),
            )

    stats_job_cls.return_value.setup_clients.assert_called_once_with(["site-1"])
    assert recipe._job is stats_job_cls.return_value


def test_fedstats_warns_for_unsupported_secret_ref():
    with patch("nvflare.recipe.fedstats.StatsJob"):
        with pytest.warns(UnsupportedSecretRefWarning, match="statistic_configs"):
            FedStatsRecipe(
                name="stats",
                stats_output_path="stats.json",
                sites=["site-1"],
                statistic_configs={"api_token": secret_ref("API_TOKEN")},
                stats_generator=Mock(),
            )
