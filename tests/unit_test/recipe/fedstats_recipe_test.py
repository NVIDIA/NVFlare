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

from unittest.mock import Mock, patch

import pytest

from nvflare.app_common.abstract.statistics_spec import Statistics
from nvflare.fuel.utils.secret_utils import PotentialSecretWarning, UnsupportedSecretRefWarning
from nvflare.recipe import secret_ref
from nvflare.recipe.fedstats import FedStatsRecipe


class SampleStatistics(Statistics):
    def features(self):
        return {}

    def count(self, dataset_name, feature_name):
        return 0


def _recipe(generator):
    return FedStatsRecipe(
        name="stats",
        stats_output_path="stats.json",
        sites=["site-1", "site-2"],
        statistic_configs={"count": {}},
        stats_generator=generator,
    )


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


@pytest.mark.parametrize("registration", ["instance", "direct", "deferred"])
def test_fedstats_registers_generator_for_each_client(registration):
    generator = SampleStatistics()

    class Registration:
        def add_to_fed_job(self, job, ctx):
            if registration == "deferred":
                return job.as_id(generator)
            return job.add_component("custom_generator", generator, ctx)

    recipe = _recipe(generator if registration == "instance" else Registration())

    for site in ["site-1", "site-2"]:
        config = recipe._job._deploy_map[site].app_config
        generator_id = config.executors[0].executor.generator_id
        assert config.components[generator_id] is generator


@pytest.mark.parametrize("invalid_id", [None, "missing", "wrong_type"])
def test_fedstats_rejects_invalid_registration_on_second_site(invalid_id):
    class Registration:
        def add_to_fed_job(self, job, ctx):
            if ctx.target == "site-2":
                if invalid_id == "wrong_type":
                    return job.add_component("wrong_type", object(), ctx)
                return invalid_id
            return job.add_component("custom_generator", SampleStatistics(), ctx)

    with pytest.raises(ValueError, match="stats_generator.*site-2"):
        _recipe(Registration())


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
