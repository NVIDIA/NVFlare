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

"""Validator setup and audit checks for the live federation test."""

import json

import numpy as np

from nvflare.apis.dxo import DataKind, from_shareable
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.abstract.model_learner import ModelLearner
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.np.constants import NPConstants
from tests.task_audit_test_utils import MODEL_SOURCE_VALUE

EVALUATION_LEARNER_PATH = "tests.evaluation_audit_test_utils.EvaluationAuditLearner"


def install_evaluation_audit_learner(config_path, config):
    validation = next(entry for entry in config["executors"] if AppConstants.TASK_VALIDATION in entry["tasks"])
    config["components"].append({"id": "validation_learner", "path": EVALUATION_LEARNER_PATH})
    validation["executor"] = {
        "path": "nvflare.app_common.executors.model_learner_executor.ModelLearnerExecutor",
        "args": {"learner_id": "validation_learner"},
    }
    config_path.write_text(json.dumps(config))


def assert_evaluation_audit_records(job_records, find_task_record):
    server_evaluation = [event for event in job_records["localhost"] if event["action"].startswith("evaluation.")]
    for name in ("site-1", "site-2"):
        client_job_audit = job_records[name]
        assignment = find_task_record(client_job_audit, "task.assignment.received", task=AppConstants.TASK_VALIDATION)
        client_evaluation = [event for event in client_job_audit if event["action"].startswith("evaluation.")]
        assert [(event["action"], event.get("message", "")) for event in client_evaluation] == [
            ("evaluation.execution.started", ""),
            ("evaluation.execution.stage_returned", "stage=learner"),
            ("evaluation.execution.stage_returned", "stage=encode_reply"),
            ("evaluation.execution.returned", "status=reply_prepared"),
        ]
        assert all(event["reference"] == assignment["reference"] for event in client_evaluation)
        result = find_task_record(
            job_records["localhost"], "task.result.received", site=name, task=AppConstants.TASK_VALIDATION
        )
        handled = [event for event in server_evaluation if event.get("reference") == result["reference"]]
        assert [(event["action"], event.get("message", "")) for event in handled] == [
            ("evaluation.result.started", ""),
            ("evaluation.result.stage_returned", "stage=store_result"),
            ("evaluation.result.returned", "status=processed"),
        ]
    assert len(server_evaluation) == 6, server_evaluation


class EvaluationAuditLearner(ModelLearner):
    def validate(self, model: FLModel) -> FLModel:
        if (
            from_shareable(self.shareable).data_kind != DataKind.WEIGHTS
            or model.params is None
            or not np.array_equal(model.params.get(NPConstants.NUMPY_KEY), [[MODEL_SOURCE_VALUE + 1]])
        ):
            raise RuntimeError("audit regression saved model did not reach the evaluation client")
        return FLModel(metrics={"accuracy": 1.0})
