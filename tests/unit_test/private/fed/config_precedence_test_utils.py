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

from nvflare.apis.executor import Executor
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import ConfigVarName, SystemConfigs
from nvflare.apis.impl.controller import Controller
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.utils.config_service import ConfigService


class CommunicationReader(FLComponent):
    def __init__(self):
        super().__init__()
        self.value = CommConfigurator().get_heartbeat_interval(60)


class ConfigReadingExecutor(Executor):
    def __init__(self):
        super().__init__()
        self.value = ConfigService.get_float_var(
            ConfigVarName.TASK_CHECK_TIMEOUT, SystemConfigs.APPLICATION_CONF, default=5.0
        )

    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        return shareable


class ConfigReadingController(Controller):
    def __init__(self):
        super().__init__()
        self.value = ConfigService.get_float_var(
            ConfigVarName.DEAD_CLIENT_GRACE_PERIOD, SystemConfigs.APPLICATION_CONF, default=60.0
        )

    def start_controller(self, fl_ctx):
        pass

    def control_flow(self, abort_signal, fl_ctx):
        pass

    def stop_controller(self, fl_ctx):
        pass
