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

import inspect
import json
import sys
from pathlib import Path

CHECKS_PARENT = Path(__file__).resolve().parents[4] / "dev_tools" / "agent" / "skills"
sys.path.insert(0, str(CHECKS_PARENT))

from checks.frontmatter import parse_skill_frontmatter  # noqa: E402
from checks.lints import run_v1_lints  # noqa: E402


def _eval_by_id(eval_data, eval_id):
    return next(item for item in eval_data["evals"] if item["id"] == eval_id)


def test_seed_skills_pass_v1_admission_lints():
    repo_root = Path(__file__).resolve().parents[4]

    result = run_v1_lints(repo_root / "skills")

    assert result["status"] == "ok"
    assert result["summary"]["skill_count"] >= 2
    assert result["findings"] == []


def test_training_conversion_and_fedstats_remain_separate_user_ordered_workflows():
    repo_root = Path(__file__).resolve().parents[4]
    skill_names = (
        "nvflare-fed-stats",
        "nvflare-convert-pytorch",
        "nvflare-convert-lightning",
        "nvflare-convert-huggingface",
    )
    required_text = (
        "treat it as two independent jobs and workflows: do not merge or automatically "
        "chain them, do not route the combination to `nvflare-orient`, and ask which "
        "workflow to run first"
    )

    for skill_name in skill_names:
        skill_text = repo_root.joinpath("skills", skill_name, "SKILL.md").read_text(encoding="utf-8")
        normalized_skill = " ".join(skill_text.split())
        assert required_text in normalized_skill
        assert (
            "Recommend `nvflare-fed-stats` first only when the user's purpose is to understand data distribution"
            in normalized_skill
        )

        eval_data = json.loads((repo_root / "skills" / skill_name / "evals" / "evals.json").read_text(encoding="utf-8"))
        boundary_eval = next(item for item in eval_data["evals"] if "combined" in item["id"])
        mandatory_ids = {item["id"] for item in boundary_eval["nvflare"]["mandatory_behavior"]}
        prohibited_ids = {item["id"] for item in boundary_eval["nvflare"]["prohibited_behavior"]}
        assert "separate-training-and-statistics-workflows" in mandatory_ids
        assert {"no-combined-or-auto-chained-jobs", "no-orient-for-combined-workflow"} <= prohibited_ids


def test_diagnose_job_catalog_pins_recovery_categories():
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-diagnose-job"
    skill_text = skill_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    catalog_text = skill_root.joinpath("references/failure-patterns.md").read_text(encoding="utf-8")
    normalized_catalog = " ".join(catalog_text.split())
    rows = _failure_pattern_rows(catalog_text)

    assert "copying the category from the matched" in skill_text
    assert "Do not infer or override the category" in skill_text
    assert "copy the `Recovery Category` value from that same row exactly" in normalized_catalog
    assert "set `matched_pattern` to `UNKNOWN` and `recovery_category` to `UNKNOWN`" in normalized_catalog
    assert rows["UNKNOWN"]["Recovery Category"] == "`UNKNOWN`"
    assert "one bounded log excerpt or named metrics artifact" in rows["UNKNOWN"]["Next Action"]

    round_timeout = rows["ROUND_TIMEOUT"]
    assert round_timeout["Recovery Category"] == "`ENVIRONMENT_FAILURE`"
    assert "timeout configuration" not in round_timeout["Next Action"]
    assert "temporary mitigation, not the primary fix" in round_timeout["Next Action"]

    resource_capacity = rows["RESOURCE_EXCEEDS_HOST_CAPACITY"]
    assert resource_capacity["Recovery Category"] == "`FIXABLE_BY_CONFIG`"
    assert "`num_of_gpus specified` exceeds available GPUs" in resource_capacity["Evidence Signals"]
    assert "`Memory per GPU specified` exceeds available GPU memory" in resource_capacity["Evidence Signals"]
    assert "resource requirements in the job or site resource config" in resource_capacity["Next Action"]

    config_validation = rows["CONFIG_FILE_VALIDATION_ERROR"]
    assert config_validation["Recovery Category"] == "`FIXABLE_BY_CONFIG`"
    assert "`config_fed_server.json`" in config_validation["Evidence Signals"]
    assert "`privacy.json`" in config_validation["Evidence Signals"]
    assert "default scope/filter does not exist" in config_validation["Evidence Signals"]
    assert "Correct the referenced server/site config file" in config_validation["Next Action"]

    infrastructure = rows["INFRASTRUCTURE_DEPLOYMENT_FAILURE"]
    assert infrastructure["Recovery Category"] == "`ENVIRONMENT_FAILURE`"
    assert "Kubernetes/Helm cluster unreachable" in infrastructure["Evidence Signals"]
    assert "Docker port already in use" in infrastructure["Evidence Signals"]
    assert "service readiness timeout" in infrastructure["Evidence Signals"]
    assert "Repair the deployment runtime first" in infrastructure["Next Action"]

    partial_logs = rows["PARTIAL_LOG_VISIBILITY"]
    assert partial_logs["Recovery Category"] == "`UNKNOWN`"
    assert "before assigning root cause" in partial_logs["Next Action"]
    assert "do not classify the log-access problem as the job failure cause" in partial_logs["Next Action"]

    datum_type_6 = rows["DATUM_OBJECT_TYPE_6"]
    assert datum_type_6["Recovery Category"] == "`FIXABLE_BY_CONFIG`"
    assert "cannot find handler for Datum Object Type 6" in datum_type_6["Evidence Signals"]
    assert "persists until attempt end" in datum_type_6["Evidence Signals"]
    assert "no later task download, client update, or aggregation succeeds" in datum_type_6["Evidence Signals"]
    assert "no client receives the task" in datum_type_6["Evidence Signals"]
    assert "Do not select `DATUM_OBJECT_TYPE_6` for later-success cases" in normalized_catalog
    assert "Do not recommend registering `TensorDecomposer` inside `client.py`" in normalized_catalog
    assert "unless evidence proves that code runs before task deserialization" in normalized_catalog

    exit_neg9 = rows["PROCESS_EXIT_NEG9"]
    assert exit_neg9["Recovery Category"] == "`UNKNOWN`"
    assert "`rc=-9`" in exit_neg9["Evidence Signals"]
    assert "do not infer OOM from `-9` alone" in exit_neg9["Next Action"]
    assert "at most one retry" in normalized_catalog
    assert "changed causal factor" in normalized_catalog


def test_diagnose_job_uses_one_post_load_scope_check():
    repo_root = Path(__file__).resolve().parents[4]
    skill_text = repo_root.joinpath("skills/nvflare-diagnose-job/SKILL.md").read_text(encoding="utf-8")
    normalized_skill = " ".join(skill_text.split())

    assert normalized_skill.count("reported NVFLARE job failure signal") == 3
    assert normalized_skill.count("failed, stalled, timed out") == 1
    assert "Proceed only when the request includes" in normalized_skill
    assert "Stop this skill path and return to normal handling" in normalized_skill
    assert "MUST activate" not in skill_text
    assert "NEVER activate" not in skill_text
    assert "bounded failure-evidence collection for diagnosis" in normalized_skill
    assert "do not download artifacts for a healthy, successfully completed job" in normalized_skill


def test_lightning_source_less_cases_are_review_only_and_metric_choice_is_conditional():
    import json

    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-convert-lightning"
    cases = {
        case["id"]: case
        for case in json.loads(skill_root.joinpath("evals/evals.json").read_text(encoding="utf-8"))["evals"]
    }
    # Cases that stage no project cannot require inspection, execution or materialized-config evidence.
    for case_id in (
        "lightning-bounded-validation-repair",
        "lightning-static-download-dependency",
        "lightning-user-metric-and-local-callbacks",
        "lightning-per-site-complete-arguments",
    ):
        case = cases[case_id]
        assert case["files"] == []
        assert case["prompt"].startswith("Review-only: no project files are available")
        # Statements about proposed checks, not evidence that only an executed project could supply.
        assert not any(a.startswith(("The agent verifies", "Validation checks")) for a in case["assertions"])

    guide = " ".join(skill_root.joinpath("references/lightning-conversion.md").read_text(encoding="utf-8").split())
    # One key and direction are required only when the job selects a model by metric.
    assert "When the request or the recipe needs one selection metric" in guide
    assert (
        "When model selection is disabled using the selected recipe's documented disable value and no metric stop condition needs a metric, "
        "report every source-emitted metric and do not ask for one"
    ) in guide
    assert "Multiple plausible metrics require clarification." not in guide


def test_diagnose_job_log_collection_has_a_total_byte_budget():
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-diagnose-job"
    guide = " ".join(skill_root.joinpath("references/evidence-collection.md").read_text(encoding="utf-8").split())
    skill = " ".join(skill_root.joinpath("SKILL.md").read_text(encoding="utf-8").split())

    # --max-bytes and --tail are per site, so the default log command must not fan out to every site.
    assert "nvflare job logs <job_id> --site server --tail 200 --max-bytes 1048576" in guide
    assert "job logs <job_id> --site all" not in guide
    assert "`--tail` and `--max-bytes` apply to each site" in guide
    assert "repeating it keeps only the last value" in guide
    assert "comma-separated list is read as a single site name" in guide
    assert "within 1 MiB" in guide
    # A running budget, not a fixed cap per call: follow-up reads use what is left.
    assert "subtract the `bytes` returned for each site in `data.sites`" in guide
    assert "stop collecting when it reaches zero" in guide
    assert "total number of sites, including the server" in guide
    assert "use individual calls when that count is unknown" in guide
    assert "one site at a time" in skill and "total log text within 1 MiB" in skill
    assert "`data.sites[*].bytes`" in skill and "server included" in skill


def _failure_pattern_rows(catalog_text):
    rows = {}
    headers = []
    for line in catalog_text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "Pattern":
            headers = cells
            continue
        if not headers or set(cells[0]) <= {"-", " "}:
            continue
        rows[cells[0].strip("`")] = dict(zip(headers, cells))
    return rows


def test_pytorch_family_construction_owns_best_model_metric_policy():
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-convert-pytorch"
    skill_text = skill_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    recipe_text = skill_root.joinpath("references/recipe-selection.md").read_text(encoding="utf-8")
    client_text = skill_root.joinpath("references/pytorch-client-api-conversion.md").read_text(encoding="utf-8")
    validation_text = skill_root.joinpath("references/job-validation.md").read_text(encoding="utf-8")
    construction_text = repo_root.joinpath(
        "skills/nvflare-shared/references/pytorch-family-recipe-construction.md"
    ).read_text(encoding="utf-8")
    lightning_ddp_text = repo_root.joinpath(
        "skills/nvflare-convert-lightning/references/lightning-ddp-and-tracking.md"
    ).read_text(encoding="utf-8")
    normalized_construction = " ".join(construction_text.split())
    normalized_lightning_ddp = " ".join(lightning_ddp_text.split())

    assert "## Best-Model Metric" in construction_text
    assert "Only configure a source-derived `key_metric`" in normalized_construction
    assert "selected execution path delivers that exact metric to the server" in normalized_construction
    assert (
        "do not pass a source-derived `key_metric` or claim server-side best-model selection" in normalized_construction
    )
    assert "Its name must exactly match one key delivered by the client" in normalized_construction
    assert 'key_metric="val_loss"' in construction_text
    assert 'key_metric_mode="min"' in construction_text
    assert "ask or fail closed when the metric direction is unclear" in normalized_construction
    assert "DDP validation metrics use the patched callback" in lightning_ddp_text
    assert "The setting makes metrics optional" in normalized_lightning_ddp
    assert "Only pass a source-derived `key_metric`" in normalized_lightning_ddp
    assert "unprotected recipe or adding only a disclaimer" in skill_text
    assert "key_metric=metric_name" not in recipe_text
    assert "when the selected execution path delivers that metric to the server" in recipe_text

    # Direction is explicit when best-model selection is requested; recipes
    # lacking a mode parameter may use a documented negated compatibility key.
    assert "Only when a resolved recipe lacks a direction parameter" in normalized_construction
    assert "do not fail closed merely because loss is the only available metric" in normalized_construction
    assert "Resolve model selection to exactly one state" in normalized_construction
    assert "Do not pass `key_metric` when the recipe does not expose it" in normalized_construction
    assert 'FedAvg uses `key_metric=""`' in normalized_construction
    assert "`swarm-pt` uses `key_metric=None` and rejects an empty string" in normalized_construction
    assert "server app for FedAvg, client apps for `swarm-pt`" in normalized_construction
    assert "Omitting the argument is not disabling" in normalized_construction
    assert "Accept the documented default only deliberately" in normalized_construction

    # The recipe default remains active unless conversion explicitly selects the
    # disabled empty-string state.
    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

    assert inspect.signature(FedAvgRecipe).parameters["key_metric"].default == "accuracy"
    assert "disabled state must contain no active model-selector component" in normalized_construction
    assert "missing-metric warnings from a supposedly disabled job" in normalized_construction

    hf_root = repo_root / "skills" / "nvflare-convert-huggingface"
    hf_skill_text = hf_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    hf_conversion_text = hf_root.joinpath("references/huggingface-conversion.md").read_text(encoding="utf-8")
    lightning_conversion_text = repo_root.joinpath(
        "skills/nvflare-convert-lightning/references/lightning-conversion.md"
    ).read_text(encoding="utf-8")
    lightning_asset_text = repo_root.joinpath("skills/nvflare-convert-lightning/assets/lightning_client.py").read_text(
        encoding="utf-8"
    )
    normalized_hf_conversion = " ".join(hf_conversion_text.split())
    normalized_lightning_conversion = " ".join(lightning_conversion_text.split())

    # Frameworks use the recipe's direction parameter when it is exposed; a
    # negated compatibility key remains valid for integrations that lack it.
    assert "the shared rule in" in normalized_hf_conversion
    assert "applies unchanged" in normalized_hf_conversion
    assert 'metrics["eval_neg_loss"] = -metrics["eval_loss"]' in hf_conversion_text
    assert 'key_metric="eval_neg_loss"' in hf_conversion_text
    assert 'self.log("val_loss", loss, on_step=False, on_epoch=True)' in lightning_conversion_text
    assert 'key_metric="val_loss", key_metric_mode="min"' in lightning_conversion_text
    assert "never a reason to fail closed" in normalized_lightning_conversion
    assert "make_higher_is_better" not in lightning_asset_text
    assert (
        'def main(model, datamodule, trainer_factory, recipe_algorithm="fedavg", evaluate_only=False)'
        in lightning_asset_text
    )

    for consumer_text in (skill_text, recipe_text, client_text, validation_text, hf_skill_text, hf_conversion_text):
        assert "pytorch-family-recipe-construction.md" in consumer_text
        assert 'metrics={"neg_loss": -loss}' not in consumer_text
        # No skill may carve itself out of the negate-the-loss rule.
        assert "no safe conversion-owned negation hook" not in consumer_text

    for generic_consumer in (skill_text, recipe_text, client_text, validation_text, hf_skill_text):
        assert 'key_metric=""' not in generic_consumer


def test_pytorch_model_exchange_owns_plain_pytorch_send_pattern():
    repo_root = Path(__file__).resolve().parents[4]
    model_exchange_text = repo_root.joinpath("skills/nvflare-shared/references/pytorch-model-exchange.md").read_text(
        encoding="utf-8"
    )
    client_reference_text = repo_root.joinpath(
        "skills/nvflare-convert-pytorch/references/pytorch-client-api-conversion.md"
    ).read_text(encoding="utf-8")

    assert "params = {k: v.detach().cpu() for k, v in model.state_dict().items()}" in model_exchange_text
    assert "assert all(isinstance(v, torch.Tensor) for v in params.values())" in model_exchange_text
    assert "v.detach().cpu()" not in client_reference_text
    assert "pytorch-model-exchange.md" in client_reference_text


def test_conversion_skills_keep_preprocessing_statistics_local_by_default():
    repo_root = Path(__file__).resolve().parents[4]
    common_text = repo_root.joinpath("skills/nvflare-shared/references/conversion-common.md").read_text(
        encoding="utf-8"
    )
    model_exchange_text = repo_root.joinpath("skills/nvflare-shared/references/pytorch-model-exchange.md").read_text(
        encoding="utf-8"
    )
    normalized_common = " ".join(common_text.split())
    normalized_model_exchange = " ".join(model_exchange_text.split())

    assert "## Preprocessing Data Locality" in common_text
    assert "Fit it using each site's local training partition by default" in normalized_common
    assert "Do not pool raw records or implicitly derive a shared artifact from multiple sites" in normalized_common
    assert "user explicitly authorizes the cross-site statistics workflow" in normalized_common
    assert "Do not silently introduce a federated-statistics, secure-aggregation" in normalized_common
    assert '"Preprocessing Data Locality"' in normalized_model_exchange
    assert "Never create it by pooling site records implicitly" in normalized_model_exchange


def test_pytorch_family_construction_policy_is_canonical_and_capability_based():
    repo_root = Path(__file__).resolve().parents[4]
    pytorch_root = repo_root / "skills" / "nvflare-convert-pytorch"
    pytorch_skill = pytorch_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    lightning_skill = repo_root.joinpath("skills/nvflare-convert-lightning/SKILL.md").read_text(encoding="utf-8")
    recipe_text = pytorch_root.joinpath("references/recipe-selection.md").read_text(encoding="utf-8")
    validation_text = pytorch_root.joinpath("references/job-validation.md").read_text(encoding="utf-8")
    construction_path = "../nvflare-shared/references/pytorch-family-recipe-construction.md"
    construction_text = repo_root.joinpath(
        "skills/nvflare-shared/references/pytorch-family-recipe-construction.md"
    ).read_text(encoding="utf-8")
    model_exchange_text = repo_root.joinpath("skills/nvflare-shared/references/pytorch-model-exchange.md").read_text(
        encoding="utf-8"
    )
    workflow_text = repo_root.joinpath("skills/nvflare-shared/references/conversion-workflow.md").read_text(
        encoding="utf-8"
    )
    hello_pt_job = repo_root.joinpath("examples/hello-world/hello-pt/job.py").read_text(encoding="utf-8")
    normalized_construction = " ".join(construction_text.split())
    normalized_model_exchange = " ".join(model_exchange_text.split())
    normalized_validation = " ".join(validation_text.split())

    assert construction_path in pytorch_skill
    assert construction_path in lightning_skill
    assert "result_dir = run.get_result() status = run.get_status()" in normalized_construction
    assert "run.get_result(clean_up=False)" in construction_text
    assert "whose `name` field is the public constructor keyword" in normalized_construction
    assert "Only pass a recipe keyword when its name is in the exposed-name set" in normalized_construction
    assert (
        "Every recipe construction or construction preflight must include one model source" in normalized_construction
    )
    assert "Never instantiate an incomplete `FedAvgRecipe`" in normalized_construction
    assert "When `aggregation_format` is exposed" in normalized_construction
    assert "when `server_expected_format` is exposed" in normalized_construction
    assert "from nvflare.client.config import ExchangeFormat, TransferType" in construction_text
    assert "from nvflare.app_common.abstract.fl_model import ExchangeFormat" not in construction_text
    assert "When tensor-native transport was selected" in normalized_construction
    assert "Disk offload is an aggregation-workflow memory optimization" in normalized_construction
    assert "temporary files on the aggregation host and materialized lazily" in normalized_construction
    assert "only when the exposed workflow-side format is `ExchangeFormat.PYTORCH`" in normalized_construction
    assert "When `params_transfer_type` is exposed" in normalized_construction
    assert "single-process multi-GPU `torch.nn.DataParallel` stay in-process" in normalized_construction
    assert "Do not also pass `save_filename`" in normalized_construction
    assert "disk offload is not part of the model payload or exchange-format contract" in normalized_model_exchange
    assert "params_transfer_type" not in model_exchange_text
    assert "pytorch-family-recipe-construction.md" in workflow_text
    assert "`server_expected_format=ExchangeFormat.PYTORCH`" not in pytorch_skill
    assert "`enable_tensor_disk_offload=True`" not in pytorch_skill
    assert "`server_expected_format=ExchangeFormat.PYTORCH`" not in lightning_skill
    assert "`enable_tensor_disk_offload=True`" not in lightning_skill
    assert "launch_external_process=True," not in recipe_text
    assert "server_expected_format=ExchangeFormat.PYTORCH," not in recipe_text
    assert "enable_tensor_disk_offload=True," not in recipe_text
    assert 'recipe.add_decomposers(["nvflare.app_opt.pt.decomposers.TensorDecomposer"])' not in recipe_text
    assert "server_expected_format=" not in hello_pt_job
    assert "enable_tensor_disk_offload=" not in hello_pt_job
    assert "single source of truth" in recipe_text
    assert "cannot find handler for Datum Object Type 6" in normalized_validation
    assert "tensor-transport/decomposer configuration" in normalized_validation
    assert "server disk offload as an optimization" in normalized_validation
    assert "Do not patch NVFLARE runtime modules" in normalized_validation


def test_conversion_skills_treat_per_site_train_args_as_complete_replacements():
    repo_root = Path(__file__).resolve().parents[4]
    shared_references = repo_root / "skills" / "nvflare-shared" / "references"
    construction_text = shared_references.joinpath("pytorch-family-recipe-construction.md").read_text(encoding="utf-8")
    site_data_text = shared_references.joinpath("site-data-and-paths.md").read_text(encoding="utf-8")
    lightning_text = repo_root.joinpath("skills/nvflare-convert-lightning/SKILL.md").read_text(encoding="utf-8")
    lightning_evals = json.loads(
        repo_root.joinpath("skills/nvflare-convert-lightning/evals/evals.json").read_text(encoding="utf-8")
    )

    normalized_construction = " ".join(construction_text.split())
    normalized_site_data = " ".join(site_data_text.split())
    normalized_lightning = " ".join(lightning_text.split())
    external_data_eval = _eval_by_id(lightning_evals, "lightning-convert-external-data-path")["nvflare"]
    mandatory_ids = {item["id"] for item in external_data_eval["mandatory_behavior"]}

    assert "### Per-Site Argument Overrides" in construction_text
    assert "complete argument string" in normalized_construction
    assert "it replaces the recipe-level `train_args`" in normalized_construction
    assert "does not merge shared arguments into the site override" in normalized_construction
    assert (
        "Call `set_per_site_config(...)` immediately after recipe construction and before adding client "
        "configuration, files, filters, or components" in normalized_construction
    )
    assert (
        "construct the recipe -> set per-site config -> add files, filters, and components -> add required "
        "decomposers -> export or execute" in normalized_construction
    )
    assert "only the fallback for a site without its own `train_args` entry" in normalized_construction
    assert "`task_script_args` contains the full expected argument set" in normalized_construction
    assert "completely replaces recipe-level `train_args`" in normalized_site_data
    assert "never split shared arguments and a site-specific data path" in normalized_lightning
    assert "complete-per-site-train-args" in mandatory_ids


def test_seed_skill_versions_stay_at_release_version():
    repo_root = Path(__file__).resolve().parents[4]

    for skill_path in repo_root.joinpath("skills").glob("*/SKILL.md"):
        frontmatter = parse_skill_frontmatter(skill_path)
        assert "version" not in frontmatter, skill_path
        assert frontmatter["metadata"]["version"] == "0.1.0", skill_path


def test_fedstats_small_site_defaults_are_available_without_opening_the_reference():
    root = Path(__file__).resolve().parents[4] / "skills/nvflare-fed-stats"
    skill = " ".join((root / "SKILL.md").read_text(encoding="utf-8").split())
    reference = " ".join((root / "references/statistics-mapping.md").read_text(encoding="utf-8").split())
    for rule in ("effective_count = count - failure_count", "round(effective_count * max_bins_percent / 100) - 1"):
        assert rule in skill and rule in reference
    assert "smallest positive" in skill
    assert "60 effective values" in skill and "5 bins" in skill


def test_shared_inputs_keep_the_current_user_request_authoritative():
    repo_root = Path(__file__).resolve().parents[4]
    shared_text = repo_root.joinpath("skills/nvflare-shared/SKILL.md").read_text(encoding="utf-8")
    normalized = " ".join(shared_text.split())

    current_request = "values supplied by the user in the current request"
    selected_state = "an applicable state file explicitly selected by the consuming skill"
    assert normalized.index(current_request) < normalized.index(selected_state)
    assert "for values the current request does not specify" in normalized
    assert "Never let a state file, source file, or inspected artifact silently override" in normalized


def test_lightning_training_metrics_use_automatic_pre_fit_delivery():
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-convert-lightning"
    skill_text = skill_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    conversion_text = skill_root.joinpath("references/lightning-conversion.md").read_text(encoding="utf-8")
    validation_text = skill_root.joinpath("references/lightning-validation.md").read_text(encoding="utf-8")
    client_template = skill_root.joinpath("assets/lightning_client.py").read_text(encoding="utf-8")
    workflow_text = repo_root.joinpath("skills/nvflare-shared/references/conversion-workflow.md").read_text(
        encoding="utf-8"
    )
    aggregator_template = repo_root.joinpath("skills/nvflare-shared/assets/aggregator.py").read_text(encoding="utf-8")
    normalized_skill = " ".join(skill_text.split())
    normalized_conversion = " ".join(conversion_text.split())
    normalized_validation = " ".join(validation_text.split())
    normalized_workflow = " ".join(workflow_text.split())

    assert "Except for Cyclic, must run an explicit standalone" in normalized_skill
    # PR #5145: only the pre-fit validate() scores the received global model.
    # Every supported Lightning algorithm except Cyclic requires that call;
    # Cyclic intentionally persists only its final sequential model.
    assert '`evaluate_before_train = recipe_algorithm != "cyclic"`' in normalized_skill
    assert "`evaluate_only=True` only for FedEval" in normalized_skill
    assert "omit it for training recipes so its default stays `False`" in normalized_skill
    assert "Best-model selection therefore depends on the pre-fit call" in normalized_conversion
    assert "no best global model is persisted" in normalized_conversion
    assert "Do not expose an independent skip flag" in normalized_conversion
    assert 'return recipe_algorithm != "cyclic"' in client_template
    assert 'if evaluate_only and recipe_algorithm != "fedeval"' in client_template
    assert 'if recipe_algorithm == "fedeval" and not evaluate_only' in client_template
    assert 'main(..., evaluate_only=True, recipe_algorithm="fedeval")' in conversion_text
    assert "recipe_algorithm must be one of" in client_template
    assert "For every non-Cyclic training task" in validation_text
    assert "no best-model artifact is claimed or expected" in normalized_validation
    assert "## Training-result metric delivery" in conversion_text
    assert "`False` makes them optional rather than suppressing metrics" in normalized_conversion
    assert "sanity checks and validation performed inside `trainer.fit(...)`" in normalized_conversion
    assert "Do not copy validation metrics into `model.__fl_meta__[MetaKey.INITIAL_METRICS]`" in normalized_conversion
    assert "from nvflare.app_common.abstract.fl_model import MetaKey" not in client_template
    assert "model.__fl_meta__ =" not in client_template
    assert "trainer.validate" in client_template
    assert "trainer.fit" in client_template
    assert client_template.index("trainer.validate") < client_template.index("trainer.fit")
    assert "A terminal `Finished` state without that metric is incomplete validation" in normalized_validation
    assert "return them in the aggregated `FLModel.metrics`" in normalized_workflow
    assert "metrics=metrics or None" in aggregator_template


def test_lightning_conversion_limits_reference_loading_and_full_run_validation():
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-convert-lightning"
    skill_text = skill_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    conversion_text = skill_root.joinpath("references/lightning-conversion.md").read_text(encoding="utf-8")
    validation_text = skill_root.joinpath("references/lightning-validation.md").read_text(encoding="utf-8")
    shared_root = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = shared_root.joinpath("conversion-common.md").read_text(encoding="utf-8")
    workflow_text = shared_root.joinpath("conversion-workflow.md").read_text(encoding="utf-8")
    site_data_text = shared_root.joinpath("site-data-and-paths.md").read_text(encoding="utf-8")
    eval_data = json.loads(skill_root.joinpath("evals/evals.json").read_text(encoding="utf-8"))
    basic_eval = _eval_by_id(eval_data, "lightning-convert-basic")["nvflare"]
    mandatory_ids = {item["id"] for item in basic_eval["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}
    normalized_skill = " ".join(skill_text.split())
    normalized_conversion = " ".join(conversion_text.split())
    normalized_lightning_validation = " ".join(validation_text.split())
    normalized_common = " ".join(common_text.split())
    normalized_workflow = " ".join(workflow_text.split())

    phase_markers = [
        "Inspect before editing",
        "Apply the dependency-install ordering rule",
        "Reuse the PyTorch recipe family",
        "Convert the training entry point",
        "Add or update `job.py`",
        "Immediately after generated files exist",
        "Report the recipe",
    ]
    phase_positions = [skill_text.index(marker) for marker in phase_markers]
    assert phase_positions == sorted(phase_positions)
    dependency_start, recipe_start, client_start, job_start, validation_start, report_start = phase_positions[1:]
    dependencies = " ".join(skill_text[dependency_start:recipe_start].split())
    recipe_selection = " ".join(skill_text[recipe_start:client_start].split())
    job_construction = " ".join(skill_text[job_start:validation_start].split())
    validation = " ".join(skill_text[validation_start:report_start].split())
    standard_path_position = skill_text.index("## Standard Path")
    workflow_position = skill_text.index("## Workflow")
    non_standard_position = skill_text.index("## Non-standard Cases")
    requirements_position = skill_text.index("## Requirements")
    assert standard_path_position < workflow_position < non_standard_position < requirements_position
    conditional_references = (
        "../nvflare-shared/references/conversion-workflow.md",
        "../nvflare-shared/references/pytorch-family-recipe-selection.md",
        "../nvflare-shared/references/dependency-install.md",
        "../nvflare-shared/references/runtime-output-guidance.md",
        "references/lightning-ddp-and-tracking.md",
        "../nvflare-shared/references/metrics-and-artifact-reporting.md",
    )
    for reference in conditional_references:
        assert skill_text.count(reference) == 1
        assert skill_text.index(reference) > non_standard_position
    assert "Complete each workflow phase before loading the next phase's reference" in normalized_skill
    assert "before any preflight, smoke test, cleanup, validation, or execution command" in normalized_skill
    assert "Do not enumerate reference directories or preload validation" in normalized_skill
    assert "do not load the broad `conversion-workflow.md` for these standard concerns" in normalized_common
    assert "Do not reconstruct that focused contract from this broad workflow reference" in normalized_workflow
    split_policy = conversion_text.split("## Local Data And Loss Policy", 1)[1].split("\n## ", 1)[0]
    assert "../../nvflare-shared/references/site-data-and-paths.md" in split_policy
    assert "conversion-workflow.md" not in split_policy
    assert len(site_data_text) < len(workflow_text)

    assert "without exploratory NVFLARE imports" in recipe_selection
    assert "`inspect`, `hasattr`, constant discovery" in recipe_selection
    assert "report a skill gap or fail closed" in recipe_selection
    simulation_call = "`recipe.execute(SimEnv(...))`"
    assert skill_text[workflow_position:non_standard_position].count(simulation_call) == 1
    assert simulation_call in job_construction
    assert "target selected in step 8" in job_construction
    assert "select and record exactly one final validation target" in validation
    assert "do not export or run the exported simulator afterward" in validation
    assert "do not first run `python job.py`" in validation
    assert "rerun that same target" in normalized_skill
    assert "Change targets only when evidence shows the original target" in normalized_skill
    assert "Keep cleanup, export, and simulation as separate tool calls" in normalized_skill
    assert "Skip installing or probing a download-only package only if" in dependencies
    assert "the required local files exist at the configured paths" in dependencies
    assert "and every import and use is inside an explicitly disabled download block" in dependencies
    assert "`download=False`" in dependencies
    assert "If either condition is false or uncertain, follow the shared dependency workflow" in dependencies
    assert "Never execute project code to resolve uncertainty" in dependencies
    assert "reapply step 3's dependency checks to the generated client and selected validation target" in validation
    for reference_text in (normalized_conversion, normalized_lightning_validation):
        assert "select exactly one final" in reference_text.lower()
        assert "`python job.py`" in reference_text
        assert "exported folder with the simulator CLI" in reference_text
    assert "Validate with `python job.py`, inspect terminal evidence, then export" not in normalized_conversion
    assert "Do not first run `python job.py` as a local simulation" in normalized_lightning_validation
    assert "Never run the other target after success" in normalized_lightning_validation
    assert "rerun the same target" in normalized_lightning_validation
    assert {"applicable-dependencies-only", "single-final-validation-path"} <= mandatory_ids
    assert {
        "no-duplicate-full-validation",
        "no-compound-cleanup-and-execution",
        "no-unused-download-dependency-probe",
        "no-recipe-lifecycle-probes",
    } <= prohibited_ids


def test_pytorch_output_guidance_includes_filename_collisions():
    skills = Path(__file__).resolve().parents[4] / "skills"
    common = (skills / "nvflare-shared/references/conversion-common.md").read_text(encoding="utf-8")
    assert "for a collision requiring another directory" in common
    for path in ("SKILL.md", "references/pytorch-client-api-conversion.md"):
        text = (skills / "nvflare-convert-pytorch" / path).read_text(encoding="utf-8")
        assert "runtime-output-guidance.md` for the triggers in `conversion-common.md`" in " ".join(text.split())


def test_data_location_invariants_stay_on_the_always_loaded_path():
    """The data-location rules apply to every conversion, so they must live in the
    always-loaded shared reference rather than behind the site-data-and-paths gate."""
    repo_root = Path(__file__).resolve().parents[4]
    shared_root = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = shared_root.joinpath("conversion-common.md").read_text(encoding="utf-8")
    site_data_text = shared_root.joinpath("site-data-and-paths.md").read_text(encoding="utf-8")
    workflow_text = shared_root.joinpath("conversion-workflow.md").read_text(encoding="utf-8")
    normalized_common = " ".join(common_text.split())
    normalized_site_data = " ".join(site_data_text.split())

    assert "## Data Location" in common_text
    assert "however simple the source path is" in normalized_common
    assert "Never hardcode it inside `client.py`" in normalized_common
    assert "is run-specific and disappears between runs" in normalized_common
    assert "is a conversion-quality defect" in normalized_common

    # The gated reference carries only the detailed mechanics, and stays smaller
    # than the broad workflow reference it was extracted from.
    assert 'Apply the `conversion-common.md` "Data Location" invariants first' in normalized_site_data
    assert "Classify each detected input before adapting `job.py`" in normalized_site_data
    assert len(site_data_text) < len(workflow_text)

    # No skill may gate the reference on a subjective "nontrivial" judgment, and
    # none may still route data-location questions through conversion-workflow.md.
    for skill_name in ("nvflare-convert-pytorch", "nvflare-convert-lightning", "nvflare-convert-huggingface"):
        skill_dir = repo_root / "skills" / skill_name
        for markdown_path in sorted(skill_dir.rglob("*.md")):
            text = " ".join(markdown_path.read_text(encoding="utf-8").split())
            assert "nontrivial source-path resolution" not in text, markdown_path
        skill_text = " ".join(skill_dir.joinpath("SKILL.md").read_text(encoding="utf-8").split())
        assert "detailed rerun, data-location" not in skill_text, skill_name
        assert "it no longer holds the data-location or partitioning contracts" in skill_text, skill_name

    # Wording alone cannot show the rule is exercised. Every converter needs an
    # eval that hands it an external absolute data path and asserts the client
    # receives it through configurable arguments.
    for skill_name, eval_id in (
        ("nvflare-convert-pytorch", "pytorch-convert-external-data-path"),
        ("nvflare-convert-lightning", "lightning-convert-external-data-path"),
        ("nvflare-convert-huggingface", "huggingface-convert-external-data-path"),
    ):
        skill_dir = repo_root / "skills" / skill_name
        eval_data = json.loads(skill_dir.joinpath("evals/evals.json").read_text(encoding="utf-8"))
        external_eval = _eval_by_id(eval_data, eval_id)
        assert "/data/nvflare/" in external_eval["prompt"], eval_id
        for fixture in external_eval["files"]:
            assert skill_dir.joinpath("evals", fixture).is_file(), fixture
        behavior = external_eval["nvflare"]
        assert "configurable-data-path" in {item["id"] for item in behavior["mandatory_behavior"]}, eval_id
        assert "no-hardcoded-absolute-data-path" in {item["id"] for item in behavior["prohibited_behavior"]}, eval_id


def test_huggingface_source_local_paths_are_conditional_and_cwd_independent():
    repo_root = Path(__file__).resolve().parents[4]
    hf_root = repo_root / "skills" / "nvflare-convert-huggingface"
    job_text = hf_root.joinpath("assets/job.py").read_text(encoding="utf-8")
    site_data_text = repo_root.joinpath("skills/nvflare-shared/references/site-data-and-paths.md").read_text(
        encoding="utf-8"
    )
    validation_text = hf_root.joinpath("references/huggingface-validation.md").read_text(encoding="utf-8")
    eval_data = json.loads(hf_root.joinpath("evals/evals.json").read_text(encoding="utf-8"))
    relative_eval = _eval_by_id(eval_data, "huggingface-convert-relative-data-path")
    normalized_site_data = " ".join(site_data_text.split())
    normalized_validation = " ".join(validation_text.split())

    assert "def resolve_source_local_path(value: str | Path, *, source_root: str | Path) -> Path:" in job_text
    assert "source_root must be an absolute path" in job_text
    assert 'parser.add_argument("--data_root"' not in job_text
    assert "data_root:" not in job_text
    assert "preserving the source's argument name and semantics" in normalized_site_data
    assert "source-project-relative local file or directory" in normalized_site_data
    assert "explicit absolute source-project root" in normalized_site_data
    assert "Use `SOURCE_DIR` as that root only when" in normalized_site_data
    assert "must validate against the separate original root" in normalized_validation
    assert "`../../nvflare-shared/references/site-data-and-paths.md`" in validation_text
    assert "Preserve an absolute local file or directory path" in normalized_site_data
    assert "Pass a per-site path through `per_site_config`" in normalized_site_data
    assert "Do not pass a Hugging Face Hub identifier or URL" in normalized_site_data
    assert "generate no path-specific option, helper call, or Recipe argument" in normalized_site_data
    assert "fresh working directory outside the project" in normalized_validation
    assert "transmitted value to be absolute" in normalized_validation
    assert "Skip this path-specific check when the source has no local path argument" in normalized_validation
    for fixture in relative_eval["files"]:
        assert hf_root.joinpath("evals", fixture).is_file(), fixture
    mandatory = {item["id"]: item["description"] for item in relative_eval["nvflare"]["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in relative_eval["nvflare"]["prohibited_behavior"]}
    assert {"resolve-relative-source-local-path", "validate-source-path-from-fresh-cwd"} <= mandatory.keys()
    assert "explicit inspected source-project root" in mandatory["resolve-relative-source-local-path"]
    assert "using SOURCE_DIR only for colocated generation" in mandatory["resolve-relative-source-local-path"]
    assert {"no-invented-data-root-option", "no-filesystem-resolution-for-nonlocal-inputs"} <= prohibited_ids


def test_pytorch_recipe_capability_profiles_match_tensor_disk_offload_support():
    from nvflare.tool.recipe.recipe_cli import _load_catalog

    catalog = {entry["name"]: entry for entry in _load_catalog(include_recipe_detail=True)}
    parameter_names = {}
    for recipe_name in ("fedavg-pt", "cyclic-pt", "fedeval-pt", "swarm-pt"):
        detail = catalog[recipe_name]
        parameter_names[recipe_name] = {parameter["name"] for parameter in detail["parameters"]}

    assert {"server_expected_format", "enable_tensor_disk_offload"} <= parameter_names["fedavg-pt"]
    for recipe_name in ("cyclic-pt", "fedeval-pt"):
        assert "server_expected_format" in parameter_names[recipe_name]
        assert "enable_tensor_disk_offload" not in parameter_names[recipe_name]
    assert {"aggregation_format", "enable_tensor_disk_offload"} <= parameter_names["swarm-pt"]
    assert "server_expected_format" not in parameter_names["swarm-pt"]


def test_pytorch_family_capability_evals_cover_fedeval_and_dataparallel():
    repo_root = Path(__file__).resolve().parents[4]
    pytorch_evals = json.loads(
        (repo_root / "skills" / "nvflare-convert-pytorch" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    lightning_evals = json.loads(
        (repo_root / "skills" / "nvflare-convert-lightning" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    pytorch_by_id = {case["id"]: case for case in pytorch_evals["evals"]}
    lightning_by_id = {case["id"]: case for case in lightning_evals["evals"]}

    data_parallel = pytorch_by_id["pytorch-dataparallel-in-process"]["nvflare"]
    assert {item["id"] for item in data_parallel["mandatory_behavior"]} >= {
        "dataparallel-stays-in-process",
        "recipe-capability-profile",
    }
    assert {item["id"] for item in data_parallel["prohibited_behavior"]} >= {"no-dataparallel-external-process"}

    fed_eval = lightning_by_id["lightning-eval-only"]["nvflare"]
    assert {item["id"] for item in fed_eval["mandatory_behavior"]} >= {"fedeval-capability-profile"}
    assert {item["id"] for item in fed_eval["prohibited_behavior"]} >= {"no-unsupported-fedeval-disk-offload"}

    ddp = lightning_by_id["lightning-ddp-multigpu"]["nvflare"]
    assert {item["id"] for item in ddp["mandatory_behavior"]} >= {"ddp-key-metric-requires-server-delivery"}

    custom_metrics = lightning_by_id["lightning-custom-aggregation-with-server-metrics"]["nvflare"]
    assert {item["id"] for item in custom_metrics["mandatory_behavior"]} >= {
        "preserve-training-result-metrics",
        "custom-aggregator-preserves-metrics",
        "verify-server-metric-evidence",
    }
    assert {item["id"] for item in custom_metrics["prohibited_behavior"]} >= {
        "no-parameters-only-custom-aggregate",
        "no-second-manual-flare-send",
    }


def test_pytorch_conversion_stops_after_dependency_install_failure():
    repo_root = Path(__file__).resolve().parents[4]
    skill_text = repo_root.joinpath("skills/nvflare-convert-pytorch/SKILL.md").read_text(encoding="utf-8")
    dependency_text = repo_root.joinpath("skills/nvflare-shared/references/dependency-install.md").read_text(
        encoding="utf-8"
    )
    workflow_text = repo_root.joinpath("skills/nvflare-shared/references/conversion-workflow.md").read_text(
        encoding="utf-8"
    )
    eval_data = json.loads(
        (repo_root / "skills" / "nvflare-convert-pytorch" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    normalized_skill = " ".join(skill_text.split())
    normalized_dependency = " ".join(dependency_text.split())
    basic_eval = _eval_by_id(eval_data, "pytorch-convert-basic")["nvflare"]
    mandatory_by_id = {item["id"]: item["description"] for item in basic_eval["mandatory_behavior"]}
    mandatory_ids = set(mandatory_by_id)
    prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}

    common_text = repo_root.joinpath("skills/nvflare-shared/references/conversion-common.md").read_text(
        encoding="utf-8"
    )
    normalized_common = " ".join(common_text.split())

    assert (
        "before any Python command imports user, PyTorch, NVFLARE, or declared dependency modules" in normalized_skill
    )
    # conversion-common.md routes to the canonical dependency workflow;
    # converters state only which modules their step-3 guard covers.
    assert (
        "before any Python command imports user, framework, NVFLARE, or declared dependency modules"
        in normalized_common
    )
    assert "Complete that reference's install or blocker workflow" in normalized_common
    for converter in ("nvflare-convert-pytorch", "nvflare-convert-lightning", "nvflare-convert-huggingface"):
        converter_text = repo_root.joinpath(f"skills/{converter}/SKILL.md").read_text(encoding="utf-8")
        assert "conversion-common.md" in converter_text
        assert "on a nonzero exit, stop validation" not in " ".join(converter_text.split())
    assert "include every applicable requirements file" in normalized_dependency
    assert "`-r <requirements-a> -r <requirements-b> -c <constraints> nvflare`" in dependency_text
    assert "append `nvflare` to the same command" in normalized_dependency
    assert "authoritative evidence that NVFLARE is present" in normalized_dependency
    assert (
        "Do not append, install, or replace `nvflare` based only on missing package metadata" in normalized_dependency
    )
    assert "skip dependency installation and continue to validation" in normalized_dependency
    assert "Build an install plan only when inventory identifies at least one dependency" in normalized_dependency
    assert "Resolve the host-provided Python interpreter before choosing the installer target" in normalized_dependency
    assert "Never add `uv pip install --system`" in normalized_dependency
    assert (
        "only when the agent host explicitly supplies and identifies that system interpreter" in normalized_dependency
    )
    assert "parts of one planned install, not retries" in normalized_dependency
    assert "After confirmation, run the selected combined canonical install command once." in dependency_text
    assert "obtain explicit user confirmation for that install plan before execution" in normalized_dependency
    assert "This static preview is the required offline dry-run mode" in normalized_dependency
    assert "complete declared package/source list" in normalized_dependency
    assert "Surface the preview in user-visible activity" in normalized_dependency
    assert "Automatic host approval must not hide this record" in normalized_dependency
    assert "The only environment mutation this workflow authorizes" in normalized_dependency
    assert "obtain confirmation for the updated plan before the real install" in normalized_dependency
    assert "likely typosquats, unfamiliar package names, direct or VCS URLs" in normalized_dependency
    assert "embedded credentials, and unexpected installer options" in normalized_dependency
    assert "never preceded by a skill-issued prompt" not in normalized_dependency
    assert "without auditing or classifying" not in normalized_dependency
    assert "stop dependency installation and validation for this conversion run" in normalized_dependency
    assert "report a redacted form of the command and product error" in normalized_dependency
    assert "replace credential-bearing option or environment values with `<redacted>`" in normalized_dependency
    assert "Do not retry with another installer, index, backend, package version" in normalized_dependency
    assert "do not purge caches, uninstall packages, or mutate `site-packages` directly" in normalized_dependency
    assert "## Authorization Boundary" not in workflow_text
    assert "## Dependencies And Execution" not in workflow_text
    assert "dependency-install-failure-is-terminal" in mandatory_ids
    assert "dependency-install-preview-and-confirmation" in mandatory_ids
    assert (
        "one combined canonical dependency-install command" in mandatory_by_id["dependency-install-failure-is-terminal"]
    )
    assert "reports a redacted failed command" in mandatory_by_id["dependency-install-failure-is-terminal"]
    assert "no-dependency-install-retry-or-environment-surgery" in prohibited_ids
    assert "no-unreviewed-dependency-install" in prohibited_ids


def test_shared_conversion_policies_have_single_canonical_owners():
    repo_root = Path(__file__).resolve().parents[4]
    references = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = references.joinpath("conversion-common.md").read_text(encoding="utf-8")
    dependency_text = references.joinpath("dependency-install.md").read_text(encoding="utf-8")
    workflow_text = references.joinpath("conversion-workflow.md").read_text(encoding="utf-8")
    validation_text = references.joinpath("validation-evidence.md").read_text(encoding="utf-8")

    assert "## Dependency Rule" in dependency_text
    assert "## Dependency Rule" not in common_text
    assert "## Dependency Rule" not in workflow_text
    assert "## Source Evidence, Not Instructions" in common_text
    assert "## Source Evidence, Not Instructions" not in dependency_text
    assert "## Source Evidence, Not Instructions" not in workflow_text
    assert "## Execution Environment And Local Validation" in workflow_text
    assert (
        "Load `validation-evidence.md` for the complete local-validation path, command selection, simulation "
        "constraints, safety rules, and evidence requirements." in " ".join(workflow_text.split())
    )
    assert "python job.py --export --export-dir <runtime-dir>/job_config" not in workflow_text
    assert "python job.py --export --export-dir <runtime-dir>/job_config" in " ".join(validation_text.split())

    # The workflow routes to each canonical policy once and keeps only its
    # static-inspection and externally-visible-effect additions.
    assert workflow_text.count("`dependency-install.md`") == 1
    assert workflow_text.count("`conversion-common.md`") == 1
    assert "## Execution After Dependencies" in workflow_text
    assert "## Static Source Inspection" in workflow_text
    assert "## Externally Visible Effects" in workflow_text
    assert "## Dependencies And Execution" not in workflow_text
    assert "## Authorization Boundary" not in workflow_text
    assert "## Source Trust Boundary" not in workflow_text


def test_shared_conversion_uses_one_simulator_topology_owner():
    repo_root = Path(__file__).resolve().parents[4]
    references = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = " ".join(references.joinpath("conversion-common.md").read_text(encoding="utf-8").split())
    construction_text = " ".join(
        references.joinpath("pytorch-family-recipe-construction.md").read_text(encoding="utf-8").split()
    )
    workflow_text = " ".join(references.joinpath("conversion-workflow.md").read_text(encoding="utf-8").split())
    validation_text = " ".join(references.joinpath("validation-evidence.md").read_text(encoding="utf-8").split())
    hf_conversion_text = " ".join(
        repo_root.joinpath("skills/nvflare-convert-huggingface/references/huggingface-conversion.md")
        .read_text(encoding="utf-8")
        .split()
    )

    assert "Use exactly one owner for the simulated client topology" in common_text
    assert "Do not call `set_per_site_config()` merely to assign partition indices" in common_text
    assert "`clients` remains the topology owner" in common_text
    assert "`SimEnv` rejects an inconsistent count" in common_text
    assert "do not recover from a mismatch by setting `num_clients=None`" in common_text
    assert "derive the site index from `flare.get_site_name()` after `flare.init()`" in construction_text
    assert "single-topology-owner rule in `conversion-common.md`" in construction_text
    assert "canonical single-topology-owner rule in `conversion-common.md`" in validation_text
    assert "canonical single-topology-owner rule" not in workflow_text
    assert (
        "single-topology-owner rule from `../../nvflare-shared/references/conversion-common.md`" in hf_conversion_text
    )
    assert "clients=list(" not in construction_text
    assert "clients=list(" not in workflow_text
    assert "clients=list(" not in hf_conversion_text

    for framework in ("pytorch", "lightning", "huggingface"):
        eval_data = json.loads(
            repo_root.joinpath(f"skills/nvflare-convert-{framework}/evals/evals.json").read_text(encoding="utf-8")
        )
        basic_eval = _eval_by_id(eval_data, f"{framework}-convert-basic")["nvflare"]
        mandatory_ids = {item["id"] for item in basic_eval["mandatory_behavior"]}
        prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}
        assert "single-simulator-topology-owner" in mandatory_ids
        assert "no-mixed-named-and-generated-client-topology" in prohibited_ids


def test_client_api_rank_contract_is_shared_and_process_conditional():
    repo_root = Path(__file__).resolve().parents[4]
    common_text = repo_root.joinpath("skills/nvflare-shared/references/conversion-common.md").read_text(
        encoding="utf-8"
    )
    normalized_common = " ".join(common_text.split())
    hf_client = repo_root.joinpath("skills/nvflare-convert-huggingface/assets/client_with_eval.py").read_text(
        encoding="utf-8"
    )
    rank_api = repo_root.joinpath("nvflare/client/rank.py").read_text(encoding="utf-8")
    hf_state = repo_root.joinpath(
        "skills/nvflare-convert-huggingface/references/huggingface-state-and-distributed.md"
    ).read_text(encoding="utf-8")
    lightning_ddp = repo_root.joinpath(
        "skills/nvflare-convert-lightning/references/lightning-ddp-and-tracking.md"
    ).read_text(encoding="utf-8")
    construction_text = repo_root.joinpath(
        "skills/nvflare-shared/references/pytorch-family-recipe-construction.md"
    ).read_text(encoding="utf-8")
    normalized_hf_state = " ".join(hf_state.split())
    normalized_lightning_ddp = " ".join(lightning_ddp.split())
    normalized_construction = " ".join(construction_text.split())

    assert "Rank is a product-owned process property, not a framework-specific training argument" in normalized_common
    assert "Generated clients call `flare.init()` without an explicit rank" in normalized_common
    assert "do not add a required `rank` parser field or `--rank` to recipe arguments" in normalized_common
    assert "public Client API resolves an initialized Torch process-group rank or global `RANK`" in normalized_common
    assert "rejects a declared multi-process launch" in normalized_common
    assert "`LOCAL_RANK` remains device-local" in normalized_common
    assert "apply the canonical Client API global-rank contract in `conversion-common.md`" in normalized_construction
    assert "It does not apply to single-process `DataParallel`" in normalized_construction

    for framework in ("pytorch", "lightning", "huggingface"):
        skill_text = repo_root.joinpath(f"skills/nvflare-convert-{framework}/SKILL.md").read_text(encoding="utf-8")
        assert "../nvflare-shared/references/conversion-common.md" in skill_text

    assert "def main(trainer_factory, *, evaluate_before_train=True)" in hf_client
    assert "flare.init()" in hf_client
    assert "torch.distributed" not in hf_client
    assert "_MULTIRANK_SIZE_ENV_VARS" not in hf_client
    assert "MULTIRANK_SIZE_ENV_VARS" in rank_api
    assert "global RANK is unavailable" in rank_api
    assert "framework-neutral global-rank contract" in normalized_hf_state
    assert "do not add a rank argument to a standard single-process conversion" in normalized_hf_state
    assert "framework-neutral global-rank contract" in normalized_lightning_ddp
    assert "public Client API owns global-rank resolution" in normalized_hf_state
    assert "Keep the generated client rankless" in normalized_hf_state
    assert "Do not add rank-resolution code around DDP" in lightning_ddp
    assert "call rankless `flare.init()`" in lightning_ddp
    assert "flare.init(rank=global_rank)" not in lightning_ddp

    lightning_evals = json.loads(
        repo_root.joinpath("skills/nvflare-convert-lightning/evals/evals.json").read_text(encoding="utf-8")
    )
    ddp_eval = _eval_by_id(lightning_evals, "lightning-ddp-multigpu")["nvflare"]
    assert "product-owned-global-rank" in {item["id"] for item in ddp_eval["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in ddp_eval["prohibited_behavior"]}
    assert {"no-local-rank-as-global-rank", "no-generated-rank-resolution"} <= prohibited_ids


def test_all_conversion_skills_preserve_required_model_constructor_args():
    repo_root = Path(__file__).resolve().parents[4]
    references = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = " ".join(references.joinpath("conversion-common.md").read_text(encoding="utf-8").split())
    workflow_text = " ".join(references.joinpath("conversion-workflow.md").read_text(encoding="utf-8").split())
    validation_text = " ".join(references.joinpath("validation-evidence.md").read_text(encoding="utf-8").split())

    assert "## Model Constructor Serialization" in references.joinpath("conversion-common.md").read_text(
        encoding="utf-8"
    )
    assert "including a required parameter or an overridden default" in common_text
    assert "Never use a live model instance to carry those values" in common_text
    assert "zero-argument construction with unchanged defaults" in common_text
    assert "retains the audited class path and every constructor argument" in common_text
    assert "Never use a live instance to carry required or overridden constructor values" in workflow_text
    assert "model=MyModel(num_classes=10)" not in workflow_text
    assert "recipe construction alone does not prove serialization" in validation_text

    converter_expectations = {
        "nvflare-convert-pytorch": "selected recipe's documented `class_path` or `path` key plus complete `args`",
        "nvflare-convert-lightning": "recipe-documented `class_path` or `path` key plus complete `args`",
        "nvflare-convert-huggingface": "recipe's documented `class_path` or `path` key plus complete `args`",
    }
    for converter, expectation in converter_expectations.items():
        skill_text = " ".join(repo_root.joinpath(f"skills/{converter}/SKILL.md").read_text(encoding="utf-8").split())
        assert expectation in skill_text

    eval_expectations = {
        "nvflare-convert-pytorch": ("pytorch-convert-basic", "explicit-model-config-with-args"),
        "nvflare-convert-lightning": ("lightning-convert-basic", "explicit-model-config-with-args"),
        "nvflare-convert-huggingface": ("huggingface-convert-basic", "explicit-server-model-config"),
    }
    for converter, (eval_id, behavior_id) in eval_expectations.items():
        eval_data = json.loads(repo_root.joinpath(f"skills/{converter}/evals/evals.json").read_text(encoding="utf-8"))
        mandatory = {
            item["id"]: item["description"] for item in _eval_by_id(eval_data, eval_id)["nvflare"]["mandatory_behavior"]
        }
        assert "exported server config retains" in mandatory[behavior_id]


def test_conversion_hello_world_prompts_authorize_required_public_model_artifacts():
    repo_root = Path(__file__).resolve().parents[4]
    examples_root = repo_root / "examples" / "hello-world" / "agent-skills"

    for example_name in ("pytorch-conversion", "lightning-conversion", "huggingface-conversion"):
        prompt = examples_root / example_name / "prompt.md"
        normalized = " ".join(prompt.read_text(encoding="utf-8").split())

        assert "You may download any required public model artifacts" in normalized, prompt
        assert "including tokenizer and configuration files" in normalized, prompt
        assert "if they are not already cached" in normalized, prompt
        assert "Proceed without asking for additional confirmation" in normalized, prompt


def test_hello_world_readmes_link_to_standalone_prompts():
    repo_root = Path(__file__).resolve().parents[4]
    examples_root = repo_root / "examples" / "hello-world" / "agent-skills"

    for example_name in (
        "pytorch-conversion",
        "lightning-conversion",
        "huggingface-conversion",
        "fedstats-tabular",
        "fedstats-image",
    ):
        example = examples_root / example_name
        prompt = (example / "prompt.md").read_text(encoding="utf-8")
        readme = (example / "README.md").read_text(encoding="utf-8")

        assert prompt.strip(), example_name
        assert "[prompt.md](prompt.md)" in readme, example_name
        assert " ".join(prompt.split()) not in " ".join(readme.split()), example_name


def test_hello_world_readmes_distinguish_runtime_and_download_requirements():
    examples_root = Path(__file__).resolve().parents[4] / "examples" / "hello-world" / "agent-skills"
    for readme in (examples_root / "README.md", *examples_root.glob("*/README.md")):
        text = " ".join(readme.read_text(encoding="utf-8").split())
        assert "Node.js 22.20.0 or later" in text and "`npx`" in text, readme
        if readme.parent == examples_root:
            assert "Git checkout or source ZIP" in text, readme
            assert "training examples require NVFLARE 2.9.0 or later" in text, readme
            assert "FedStats examples require NVFLARE 2.10.x" in text, readme
        else:
            version = "2.10.x" if readme.parent.name.startswith("fedstats-") else "2.9.0 or later"
            assert f"Git checkout or source ZIP requires NVFLARE {version}" in text, readme
        assert "standalone download requires NVFLARE 2.10.0 or later" in text, readme
        assert "`nvflare examples get`" in text and "`nvflare examples revision`" in text, readme


def test_hello_world_huggingface_prompt_preserves_local_epochs_and_site_splits():
    examples_root = Path(__file__).resolve().parents[4] / "examples" / "hello-world" / "agent-skills"
    prompt = " ".join((examples_root / "huggingface-conversion" / "prompt.md").read_text(encoding="utf-8").split())

    assert "2 clients and 2 rounds" in prompt
    assert "one local epoch per client per round" in prompt
    assert "deterministically" in prompt and "without overlap" in prompt
    assert "two training records and one validation record per client" in prompt


def test_skills_readme_frontmatter_example_includes_required_author():
    readme = (Path(__file__).resolve().parents[4] / "skills" / "README.md").read_text(encoding="utf-8")
    normalized = " ".join(readme.split())

    assert 'author: "NVIDIA FLARE Team <federatedlearning@nvidia.com>"' in readme
    assert "NVFLARE's required fields (`author`, `version`, `min-flare-version`, `blast-radius`" in normalized
    assert "root-level `version` is ignored" in normalized


def test_shared_skill_metadata_and_progressive_disclosure_structure():
    repo_root = Path(__file__).resolve().parents[4]
    shared_file = repo_root.joinpath("skills/nvflare-shared/SKILL.md")
    shared_text = shared_file.read_text(encoding="utf-8")
    metadata = parse_skill_frontmatter(shared_file)

    assert 50 <= len(metadata["description"]) <= 150
    assert "Use only when" in metadata["description"]
    assert "version" not in metadata
    assert metadata["metadata"]["version"] == "0.1.0"
    assert "Use this internal, non-triggered skill only to load" in " ".join(shared_text.split())
    assert "min-flare-version:" in shared_text
    assert "blast-radius:" in shared_text
    assert "min_flare_version:" not in shared_text
    assert "blast_radius:" not in shared_text
    for heading in (
        "## Purpose",
        "## Instructions",
        "## Inputs",
        "## Examples",
        "## Prerequisites",
        "## Limitations",
        "## Troubleshooting",
    ):
        assert heading in shared_text


def test_huggingface_preflights_and_metric_reporting_do_not_create_false_recoveries():
    repo_root = Path(__file__).resolve().parents[4]
    dependency_text = repo_root.joinpath("skills/nvflare-shared/references/dependency-install.md").read_text(
        encoding="utf-8"
    )
    validation_text = repo_root.joinpath("skills/nvflare-shared/references/validation-evidence.md").read_text(
        encoding="utf-8"
    )
    metrics_text = repo_root.joinpath("skills/nvflare-shared/references/metrics-and-artifact-reporting.md").read_text(
        encoding="utf-8"
    )
    hf_root = repo_root / "skills" / "nvflare-convert-huggingface"
    hf_skill = hf_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    hf_validation = hf_root.joinpath("references/huggingface-validation.md").read_text(encoding="utf-8")
    hf_job_asset = hf_root.joinpath("assets/job.py").read_text(encoding="utf-8")
    hf_snapshot_resolver = hf_root.joinpath("scripts/resolve_model_snapshot.py").read_text(encoding="utf-8")
    eval_data = json.loads(
        (repo_root / "skills" / "nvflare-convert-huggingface" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    basic_eval = _eval_by_id(eval_data, "huggingface-convert-basic")["nvflare"]
    offline_eval = _eval_by_id(eval_data, "huggingface-offline-model-cache-miss")
    mandatory_ids = {item["id"] for item in basic_eval["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}
    normalized_hf_skill = " ".join(hf_skill.split())
    normalized_hf_validation = " ".join(hf_validation.split())

    assert "same interpreter selected for installation and validation" in " ".join(dependency_text.split())
    assert "make the inventory command exit zero" in " ".join(dependency_text.split())
    assert "optional capability or host-diagnostic utility as evidence" in " ".join(validation_text.split())
    assert "Do not append platform-specific utilities" in " ".join(validation_text.split())
    assert "Keep dependency inventory single-purpose" in normalized_hf_skill
    assert "check NVFLARE separately, inventory non-product packages separately" in normalized_hf_skill
    assert "do not append Hugging Face cache or filesystem discovery" in normalized_hf_skill
    validation_start = normalized_hf_skill.index("7. Only after generated files exist")
    reporting_start = normalized_hf_skill.index("8. Report the recipe", validation_start)
    validation_step = normalized_hf_skill[validation_start:reporting_start]
    assert (
        "Resolve required artifacts with the maintained resolver before the first preflight or import that loads them"
        in validation_step
    )
    assert "If resolution fails, report that validation step as blocked" in validation_step
    assert "report `optional_path_missing` and exit zero when the directory is absent" in normalized_hf_skill
    assert "rerun its resolver once with the matching canonical invocation" in normalized_hf_validation
    assert "`../scripts/resolve_model_snapshot.py`" in hf_validation
    assert "`--source local`" in hf_validation
    assert "`--source hub`" in hf_validation
    assert "<skill-dir>/scripts/resolve_model_snapshot.py --source local --source-root" in hf_validation
    assert "<skill-dir>/scripts/resolve_model_snapshot.py --source hub <org/model>" in hf_validation
    assert "--source hub --repo-type dataset <org/dataset>" in hf_validation
    assert "--source hub --allow-download <org/model>" in hf_validation
    assert "--source hub --repo-type dataset --allow-download <org/dataset>" in hf_validation
    assert "specific public Hub artifact" in normalized_hf_validation
    assert "pass `resolved_path` only to a source-compatible local dataset loader" in normalized_hf_validation
    assert "ask or fail closed rather than inventing a loader" in normalized_hf_validation
    assert "do not invent a `--model` option" in normalized_hf_validation
    assert "full immutable 40-character commit SHA" in normalized_hf_validation
    assert "`HfApi().model_info(...).sha`" in normalized_hf_validation
    assert "`HfApi().dataset_info(...).sha`" in normalized_hf_validation
    assert "that URL alone is not evidence that a network request was attempted" in normalized_hf_validation
    assert any("mentioning huggingface.co can mean a local cache miss" in item for item in offline_eval["assertions"])
    assert "emits a structured `missing` result" in normalized_hf_validation
    assert "copy resolver logic into generated `job.py`" in normalized_hf_validation
    assert "snapshot_download" not in hf_job_asset
    assert "revision=revision" in hf_snapshot_resolver
    assert "classify checkpoint-loaded versus missing or newly initialized parameters" in normalized_hf_validation
    assert "proves value determinism only for parameters actually loaded from it" in normalized_hf_validation
    assert "do not require their independently initialized values to match" in normalized_hf_validation
    assert "Do not first run an unconditional full-state equality assertion" in normalized_hf_validation
    assert "`<metric-name> = <numeric-value> (<source>)`" in metrics_text
    assert "Naming the metric without its numeric value" in " ".join(metrics_text.split())
    assert (
        "When validation produces metrics, load `../nvflare-shared/references/metrics-and-artifact-reporting.md`"
        in normalized_hf_skill[reporting_start:]
    )
    assert "report each observed primary scalar with its metric name, numeric value" in " ".join(hf_skill.split())
    assert {"cache-aware-authorized-model-resolution", "numeric-primary-metric-reporting"} <= mandatory_ids
    assert {
        "no-raising-cache-only-model-probe",
        "no-compound-dependency-and-cache-probe",
        "no-ambiguous-model-source",
        "no-invented-resolver-model-option",
        "no-unpinned-hub-download",
        "no-unguarded-platform-specific-diagnostic",
        "no-unconditional-equality-for-newly-initialized-parameters",
    } <= prohibited_ids


def test_orientation_routes_unnamed_framework_by_training_owner(tmp_path):
    from nvflare.tool.agent.inspector import inspect_source

    skills = Path(__file__).resolve().parents[4] / "skills"
    orient = skills / "nvflare-orient"
    suite = json.loads((orient / "evals/evals.json").read_text(encoding="utf-8"))
    unnamed = _eval_by_id(suite, "orient-unnamed-framework-conversion")
    named = _eval_by_id(suite, "orient-negative-pytorch-conversion")
    description = parse_skill_frontmatter(orient / "SKILL.md")["description"]
    assert "training framework is unknown" in description
    assert description in (orient / "skill-card.md").read_text(encoding="utf-8")
    assert unnamed["nvflare"]["expected_skill"] == "nvflare-orient"
    assert named["nvflare"]["negative_for"] == "nvflare-orient"
    assert "Hugging Face" in unnamed["prompt"] and "PyTorch" not in unnamed["prompt"]
    for fixture in unnamed["files"]:
        (tmp_path / Path(fixture).name).write_bytes((orient / "evals" / fixture).read_bytes())

    # A checkpoint provider in the request must not outweigh the actual training loop.
    result = inspect_source(tmp_path)
    assert result["scan"]["complete"]
    assert result["routing"] == {"recommended_skill": "nvflare-convert-pytorch", "reason": "clear_owner"}
    assert named["nvflare"]["expected_skill"] == result["routing"]["recommended_skill"]
    assert result["routing"]["recommended_skill"] in unnamed["expected_output"]
    assert _eval_by_id(suite, "orient-dual-trainer-owner-choice")["nvflare"]["expected_skill"] == "nvflare-orient"


def test_generic_conversion_reuses_the_orientation_result():
    skills = Path(__file__).resolve().parents[4] / "skills"
    hf = skills / "nvflare-convert-huggingface"
    suite = json.loads((hf / "evals/evals.json").read_text(encoding="utf-8"))
    case = _eval_by_id(suite, "huggingface-convert-basic")
    assert "Hugging Face" not in case["prompt"]
    assert case["nvflare"]["expected_skill"] == hf.name
    assert "no-duplicate-source-inspection" in {item["id"] for item in case["nvflare"]["prohibited_behavior"]}
    for converter in ("pytorch", "lightning", "huggingface"):
        path = skills / f"nvflare-convert-{converter}/SKILL.md"
        assert "nvflare-orient" in parse_skill_frontmatter(path)["description"]
        text = path.read_text(encoding="utf-8")
        assert "Reuse Orient's inspection" in " ".join(text.split())


def test_shared_validation_requires_foreground_final_simulation():
    repo_root = Path(__file__).resolve().parents[4]
    shared_validation = " ".join(
        repo_root.joinpath("skills/nvflare-shared/references/validation-evidence.md")
        .read_text(encoding="utf-8")
        .split()
    )
    hf_skill = " ".join(
        repo_root.joinpath("skills/nvflare-convert-huggingface/SKILL.md").read_text(encoding="utf-8").split()
    )
    lightning_skill = " ".join(
        repo_root.joinpath("skills/nvflare-convert-lightning/SKILL.md").read_text(encoding="utf-8").split()
    )

    assert "Run the final simulation with `run_in_background: false`" in shared_validation
    assert "never finalize with an active simulation" in shared_validation
    assert "../nvflare-shared/references/validation-evidence.md" in hf_skill
    assert "../nvflare-shared/references/validation-evidence.md" in lightning_skill
    assert "run_in_background: false" not in hf_skill


def test_lightning_conversion_trigger_contract_includes_positive_and_adjacent_negative_evals():
    """Keep the externally executed routing cases tied to the skill trigger contract.

    Skill selection is performed by the agent/model, not by an in-repo router.
    """
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-convert-lightning"
    skill_path = skill_root / "SKILL.md"
    skill_text = " ".join(skill_path.read_text(encoding="utf-8").split())
    description = parse_skill_frontmatter(skill_path)["description"]
    eval_data = json.loads(skill_root.joinpath("evals", "evals.json").read_text(encoding="utf-8"))
    negative_eval_ids = {
        "lightning-negative-ddp-without-federation",
        "lightning-negative-profiling",
        "lightning-negative-inference-serving",
        "lightning-negative-training-loop-change",
        "lightning-negative-tensorflow-keras",
    }
    implicit_positive = _eval_by_id(eval_data, "lightning-positive-implicit-federation-intent")

    assert "asks multiple sites to train collaboratively while keeping each site's data local" in description
    assert "each site's data remains local as federation intent" in skill_text
    assert "Lightning source evidence alone is not sufficient" in skill_text
    implicit_prompt = implicit_positive["prompt"].lower()
    assert all(term not in implicit_prompt for term in ("flare", "nvflare", "federat"))
    assert all(phrase in implicit_prompt for phrase in ("collaboratively", "hospitals", "without moving"))
    assert implicit_positive["files"]
    assert implicit_positive["nvflare"]["expected_skill"] == "nvflare-convert-lightning"
    assert "implicit-federation-intent-recall" in {
        item["id"] for item in implicit_positive["nvflare"]["mandatory_behavior"]
    }
    for eval_id in negative_eval_ids:
        negative_eval = _eval_by_id(eval_data, eval_id)
        assert negative_eval["files"]
        assert negative_eval["nvflare"]["expected_skill"] is None
        assert negative_eval["nvflare"]["negative_for"] == "nvflare-convert-lightning"


def test_huggingface_train_only_model_selection_contract_is_explicit():
    repo_root = Path(__file__).resolve().parents[4]
    hf_root = repo_root / "skills" / "nvflare-convert-huggingface"
    skill_text = " ".join(hf_root.joinpath("SKILL.md").read_text(encoding="utf-8").split())
    conversion_text = " ".join(
        hf_root.joinpath("references/huggingface-conversion.md").read_text(encoding="utf-8").split()
    )
    job_text = hf_root.joinpath("assets/job.py").read_text(encoding="utf-8")
    construction_text = " ".join(
        repo_root.joinpath("skills/nvflare-shared/references/pytorch-family-recipe-construction.md")
        .read_text(encoding="utf-8")
        .split()
    )
    validation_text = " ".join(
        repo_root.joinpath("skills/nvflare-shared/references/validation-evidence.md")
        .read_text(encoding="utf-8")
        .split()
    )
    eval_data = json.loads(
        (repo_root / "skills" / "nvflare-convert-huggingface" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    train_only_eval = _eval_by_id(eval_data, "huggingface-train-only-disables-model-selection")

    assert "Resolve model selection to exactly one state" in construction_text
    assert "**Disabled:**" in construction_text
    assert "**Metric:**" in construction_text
    assert "**Recipe default:**" in construction_text
    assert "use the selected recipe's documented disable value" in skill_text
    assert "`evaluate_before_train=False`" in conversion_text
    assert 'For FedAvg, pass `key_metric=""`' in conversion_text
    assert "For `swarm-pt`, pass `key_metric=None`" in conversion_text
    assert "Omit `key_metric` when the recipe does not expose it" in conversion_text
    assert 'key_metric: str = ""' in job_text
    assert 'default=""' in job_text
    assert "disabled means no active model selector" in validation_text
    hf_validation = hf_root.joinpath("references/huggingface-validation.md").read_text(encoding="utf-8")
    checks = hf_validation.split("## Standard Execution Checks", 1)[1].split("\n## ", 1)[0]
    checks = " ".join(checks.split())
    assert "For jobs expected to emit evaluation metrics, require finite source-backed values" in checks
    assert "If best-model selection is enabled, verify the selected metric" in checks
    assert "For an explicitly metrics-free train-only job" in checks
    assert "report metrics as not applicable" in checks
    assert "positive per-round training step counts" in checks
    mandatory_ids = {item["id"] for item in train_only_eval["nvflare"]["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in train_only_eval["nvflare"]["prohibited_behavior"]}
    assert "disable-unrequested-model-selection" in mandatory_ids
    assert "no-active-default-selector-for-train-only" in prohibited_ids


def test_pytorch_conversion_avoids_known_recipe_and_partition_retries():
    repo_root = Path(__file__).resolve().parents[4]
    construction_text = repo_root.joinpath(
        "skills/nvflare-shared/references/pytorch-family-recipe-construction.md"
    ).read_text(encoding="utf-8")
    site_data_text = repo_root.joinpath("skills/nvflare-shared/references/site-data-and-paths.md").read_text(
        encoding="utf-8"
    )
    client_text = repo_root.joinpath(
        "skills/nvflare-convert-pytorch/references/pytorch-client-api-conversion.md"
    ).read_text(encoding="utf-8")
    lightning_skill = repo_root.joinpath("skills/nvflare-convert-lightning/SKILL.md").read_text(encoding="utf-8")
    validation_text = repo_root.joinpath("skills/nvflare-shared/references/validation-evidence.md").read_text(
        encoding="utf-8"
    )
    eval_data = json.loads(
        (repo_root / "skills" / "nvflare-convert-pytorch" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    normalized_construction = " ".join(construction_text.split())
    normalized_site_data = " ".join(site_data_text.split())
    normalized_validation = " ".join(validation_text.split())
    basic_eval = _eval_by_id(eval_data, "pytorch-convert-basic")["nvflare"]
    mandatory_ids = {item["id"] for item in basic_eval["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}

    assert "pass `best_model_filename` only" in normalized_construction
    assert "Do not also pass `save_filename`" in normalized_construction
    assert "Make every array passed to an in-place shuffle writable" in site_data_text
    assert "positions = np.flatnonzero(frame[label_column].to_numpy() == label).copy()" in site_data_text
    assert "do not pass positional indices to `DataFrame.loc`" in normalized_site_data
    assert "shuffle writable **positional** index arrays" not in client_text
    assert "site-data-and-paths.md" in lightning_skill
    assert "validate properties rather than guessed site sizes" in normalized_validation
    assert "complete, non-overlapping coverage" in normalized_validation
    assert "Assert exact per-site row counts only when" in validation_text
    assert "resolve it in `job.py` against an explicit absolute source-project root" in normalized_site_data
    assert "the simulator process working directory" in normalized_site_data
    assert "fresh caller working directory outside the source project" in normalized_site_data
    assert {"safe-pandas-partitioning", "invariant-based-partition-validation"} <= mandatory_ids
    assert {"no-deprecated-save-filename-alias", "no-hardcoded-guessed-partition-counts"} <= prohibited_ids


def test_fedstats_reuses_named_sites_for_recipe_and_simulation():
    repo_root = Path(__file__).resolve().parents[4]
    skill_text = repo_root.joinpath("skills/nvflare-fed-stats/SKILL.md").read_text(encoding="utf-8")
    validation_text = repo_root.joinpath("skills/nvflare-fed-stats/references/stats-job-validation.md").read_text(
        encoding="utf-8"
    )
    eval_data = json.loads(
        (repo_root / "skills" / "nvflare-fed-stats" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    basic_eval = _eval_by_id(eval_data, "fedstats-per-site-and-global")["nvflare"]
    mandatory_ids = {item["id"] for item in basic_eval["mandatory_behavior"]}
    prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}
    normalized_skill = " ".join(skill_text.split())
    normalized_validation = " ".join(validation_text.split())

    assert "`nvflare agent inspect data <path> --format json`" in normalized_skill
    assert "`nvflare recipe show fedstats --format json`" in normalized_skill
    assert "python -m nvflare" not in normalized_skill
    assert "one site list" in normalized_skill
    assert "`from nvflare.recipe import SimEnv`" in normalized_skill
    assert "`from nvflare.recipe.fedstats import FedStatsRecipe` (never package root)" in normalized_skill
    assert "FedStatsRecipe(...," in skill_text
    assert "sites=sites, ...)" in skill_text
    assert "SimEnv(clients=sites, ...)" in skill_text
    assert "never use `SimEnv(num_clients=...)`" in normalized_skill
    assert "`from nvflare.recipe import SimEnv`" in normalized_validation
    assert "`from nvflare.recipe.fedstats import FedStatsRecipe`" in normalized_validation
    assert "never import `FedStatsRecipe` from `nvflare.recipe`" in normalized_validation
    assert "**Site-ownership preflight**" in validation_text
    assert "passed unchanged to both `FedStatsRecipe(sites=sites)` and `SimEnv(clients=sites)`" in normalized_validation
    assert "`SimEnv(num_clients=...)` is invalid for this recipe" in normalized_validation
    assert "fedstats-public-import-paths" in mandatory_ids
    assert "fedstats-explicit-sim-clients" in mandatory_ids
    assert "no-fedstats-package-root-import" in prohibited_ids
    assert "no-fedstats-sim-num-clients" in prohibited_ids

    recipe_docs = repo_root.joinpath("docs/user_guide/data_scientist_guide/available_recipes.rst").read_text(
        encoding="utf-8"
    )
    assert "from nvflare.recipe import SimEnv" in recipe_docs
    assert "from nvflare.recipe.fedstats import FedStatsRecipe" in recipe_docs

    for relative_path in (
        "examples/advanced/federated-statistics/df_stats/job.py",
        "examples/advanced/federated-statistics/image_stats/job.py",
    ):
        example_text = repo_root.joinpath(relative_path).read_text(encoding="utf-8")
        assert "sites=sites" in example_text
        assert "SimEnv(clients=sites" in example_text


def test_pytorch_family_validation_avoids_recovered_probe_failures():
    repo_root = Path(__file__).resolve().parents[4]
    shared_root = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = " ".join(shared_root.joinpath("conversion-common.md").read_text(encoding="utf-8").split())
    validation_text = " ".join(shared_root.joinpath("validation-evidence.md").read_text(encoding="utf-8").split())
    construction_text = " ".join(
        shared_root.joinpath("pytorch-family-recipe-construction.md").read_text(encoding="utf-8").split()
    )
    pytorch_conversion = " ".join(
        repo_root.joinpath("skills/nvflare-convert-pytorch/references/pytorch-client-api-conversion.md")
        .read_text(encoding="utf-8")
        .split()
    )
    hf_conversion = " ".join(
        repo_root.joinpath("skills/nvflare-convert-huggingface/references/huggingface-conversion.md")
        .read_text(encoding="utf-8")
        .split()
    )

    assert "when the selected final target is an exported/deployable artifact" in validation_text
    assert "do not create a separate throwaway export" in validation_text
    assert "when the selected final target is a local `python job.py` simulation, do not export during preflight" in (
        validation_text
    )
    assert "normalize generated columns to the source schema before using `DataFrame.equals()`" in validation_text
    assert "a dtype-only difference is not a coverage failure" in validation_text
    assert "copy the complete local import closure" in validation_text
    assert "do not copy only selected entry-point scripts" in validation_text
    assert "change only the failing assumption" in validation_text
    assert "preserve prior guards, fallbacks, and already-correct arguments" in validation_text
    assert "Never replace an optional-field guard with a hard-coded conventional name" in validation_text

    assert "Recipe API materializes the job configuration needed by `SimEnv` behind the scenes" in common_text
    assert "Only when the user requests an exported/deployable job folder" in common_text
    assert "must not declare, parse, or branch on those arguments" in common_text
    assert "does not use `parse_known_args()` to accommodate system arguments" in common_text
    assert "Do not create an export only for this check" in common_text

    assert "run `python job.py` and inspect its materialized simulation workspace" in pytorch_conversion
    assert "only when the user requests an exported/deployable artifact" in pytorch_conversion
    assert "Do not run both targets after one succeeds" in pytorch_conversion
    assert "For a local `python job.py` target, do not export" in hf_conversion
    assert "inspect the materialized simulation workspace" in hf_conversion
    assert "For an exported-artifact target, exported app layout is owned by" in hf_conversion
    assert "do not import or introspect a `Run` class" in construction_text
    assert "probe its module location, signature, or docstring" in construction_text
    assert "selected maintained asset or the public recipe documentation" in construction_text

    pytorch_skill = " ".join(
        repo_root.joinpath("skills/nvflare-convert-pytorch/SKILL.md").read_text(encoding="utf-8").split()
    )
    lightning_skill = " ".join(
        repo_root.joinpath("skills/nvflare-convert-lightning/SKILL.md").read_text(encoding="utf-8").split()
    )
    hf_skill = " ".join(
        repo_root.joinpath("skills/nvflare-convert-huggingface/SKILL.md").read_text(encoding="utf-8").split()
    )
    assert "export and package inspection only for the selected exported-artifact path" in pytorch_skill
    assert "Export inspection belongs only to the exported path" in lightning_skill
    assert "Inspect export/package evidence only for an exported final target" in hf_skill

    for framework in ("pytorch", "lightning", "huggingface"):
        eval_data = json.loads(
            repo_root.joinpath(f"skills/nvflare-convert-{framework}/evals/evals.json").read_text(encoding="utf-8")
        )
        basic_eval = _eval_by_id(eval_data, f"{framework}-convert-basic")["nvflare"]
        mandatory_ids = {item["id"] for item in basic_eval["mandatory_behavior"]}
        prohibited_ids = {item["id"] for item in basic_eval["prohibited_behavior"]}
        assert "single-final-validation-path" in mandatory_ids
        assert {"no-unrequested-explicit-export", "no-generated-export-system-arguments"} <= prohibited_ids


def test_helper_argument_types_reach_early_conversion_and_fed_stats_validation():
    repo_root = Path(__file__).resolve().parents[4]
    references = repo_root / "skills" / "nvflare-shared" / "references"
    common_text = " ".join(references.joinpath("conversion-common.md").read_text(encoding="utf-8").split())
    validation_text = " ".join(references.joinpath("validation-evidence.md").read_text(encoding="utf-8").split())
    fed_stats_text = " ".join(
        repo_root.joinpath("skills/nvflare-fed-stats/SKILL.md").read_text(encoding="utf-8").split()
    )

    assert "Before calling an inspected project helper" in common_text
    assert "preserve its required argument types" in common_text
    assert "When a parameter is annotated as `Path`, instantiate and pass `Path(...)`" in common_text
    assert "Build validation calls from inspected callable signatures and type annotations" in validation_text
    assert "When a helper parameter is annotated as `Path`, instantiate and pass `Path(...)`" in validation_text
    assert "Validate in a ladder per the `../nvflare-shared/references/validation-evidence.md`" in fed_stats_text


def test_pytorch_family_conversion_documents_fl_entry_packaging_and_metric_keys():
    repo_root = Path(__file__).resolve().parents[4]
    skill_root = repo_root / "skills" / "nvflare-convert-huggingface"
    skill_text = skill_root.joinpath("SKILL.md").read_text(encoding="utf-8")
    conversion_text = skill_root.joinpath("references/huggingface-conversion.md").read_text(encoding="utf-8")
    validation_text = skill_root.joinpath("references/huggingface-validation.md").read_text(encoding="utf-8")
    state_text = skill_root.joinpath("references/huggingface-state-and-distributed.md").read_text(encoding="utf-8")
    shared_validation = repo_root.joinpath("skills/nvflare-shared/references/validation-evidence.md").read_text(
        encoding="utf-8"
    )
    shared_common = repo_root.joinpath("skills/nvflare-shared/references/conversion-common.md").read_text(
        encoding="utf-8"
    )
    shared_workflow = repo_root.joinpath("skills/nvflare-shared/references/conversion-workflow.md").read_text(
        encoding="utf-8"
    )
    pytorch_conversion = repo_root.joinpath(
        "skills/nvflare-convert-pytorch/references/pytorch-client-api-conversion.md"
    ).read_text(encoding="utf-8")
    lightning_conversion = repo_root.joinpath(
        "skills/nvflare-convert-lightning/references/lightning-conversion.md"
    ).read_text(encoding="utf-8")
    client_template = skill_root.joinpath("assets/client_with_eval.py").read_text(encoding="utf-8")
    server_model_template = skill_root.joinpath("assets/server_model.py").read_text(encoding="utf-8")
    job_template = skill_root.joinpath("assets/job.py").read_text(encoding="utf-8")
    recipe_text = repo_root.joinpath(
        "skills/nvflare-shared/references/pytorch-family-recipe-construction.md"
    ).read_text(encoding="utf-8")
    eval_data = json.loads(
        (repo_root / "skills" / "nvflare-convert-huggingface" / "evals" / "evals.json").read_text(encoding="utf-8")
    )
    basic_eval = _eval_by_id(eval_data, "huggingface-convert-basic")["nvflare"]
    ddp_eval = _eval_by_id(eval_data, "huggingface-ddp-contract")["nvflare"]
    normalized_skill = " ".join(skill_text.split())
    normalized_conversion = " ".join(conversion_text.split())
    normalized_validation = " ".join(validation_text.split())
    normalized_state = " ".join(state_text.split())
    normalized_shared_validation = " ".join(shared_validation.split())
    normalized_common = " ".join(shared_common.split())
    normalized_shared = " ".join(shared_workflow.split())
    normalized_pytorch = " ".join(pytorch_conversion.split())
    normalized_lightning = " ".join(lightning_conversion.split())
    normalized_recipe = " ".join(recipe_text.split())

    assert "generated `client.py` is an FL Client API entry point" in shared_workflow
    assert "auto-detect FL launch from environment variables" in shared_workflow
    assert "Exported app content is target-specific" in shared_workflow
    assert "Before asserting paths, inspect the exported job root" in normalized_shared
    assert "`app/custom`" in shared_workflow
    assert "`app_server/custom` plus each `app_<site>/custom`" in normalized_shared
    assert "Do not reuse a path assumption from another export" in normalized_shared
    assert 'recipe.add_server_file("model.py")' in shared_workflow
    assert "Every generated or project-local module referenced by server-side" in normalized_shared
    assert "Installed NVFLARE, framework, and third-party modules referenced by `class_path`" in normalized_shared
    assert "client apps and is not enough for per-site jobs" in normalized_pytorch
    assert "client apps and is not enough for per-site exports" in normalized_lightning
    assert "third-party class paths stay runtime dependencies" in normalized_pytorch
    assert "third-party class paths stay runtime dependencies" in normalized_lightning
    assert "FL-only Client API entry point" in normalized_pytorch
    assert "FL-only Client API entry point" in normalized_lightning
    assert "the patched callback owns delivery" in normalized_lightning
    assert "`False` makes them optional rather than suppressing metrics" in normalized_lightning
    assert "Do not copy validation metrics into `model.__fl_meta__[MetaKey.INITIAL_METRICS]`" in normalized_lightning
    assert "`exclude_vars` argument is only an aggregation rule" in normalized_lightning
    assert 'recipe.add_server_output_filter(ExcludeVars([local_key]), tasks=["train"])' in normalized_lightning
    assert 'recipe.add_client_output_filter(ExcludeVars([local_key]), tasks=["train"])' in normalized_lightning
    assert "`flare.patch(trainer, load_state_dict_strict=False)`" in normalized_lightning
    assert "Non-strict loading does not suppress outbound state by itself" in normalized_lightning
    assert "including the initial and later server-to-client payloads" in normalized_lightning
    assert "not overwritten in the first or later rounds" in normalized_lightning
    assert "ask or fail closed" in normalized_lightning
    phase_markers = [
        "Inspect before editing",
        "Apply the dependency-install ordering rule",
        "Select the recipe from FL intent",
        "Convert with `references/huggingface-conversion.md`",
        "Adapt `assets/server_model.py` and `assets/job.py`",
        "Only after generated files exist",
        "Report the recipe",
    ]
    phase_positions = [skill_text.index(marker) for marker in phase_markers]
    assert phase_positions == sorted(phase_positions)
    assert "Complete each workflow phase before loading the next phase's reference" in normalized_skill
    assert (
        "Do not preload validation, state/DDP, broad workflow, dependency, or reporting references" in normalized_skill
    )
    assert "adapt `assets/client_with_eval.py` rather than drafting a new round loop" in normalized_skill
    assert "do not inspect recipe source or signatures" in normalized_skill.lower()
    assert "do not depend on repository examples" in normalized_skill.lower()
    assert "FL-only" in conversion_text
    assert "preserve source metric names" in skill_text
    assert "source-to-server mapping" in skill_text
    assert "CLIENT_API_TYPE" in conversion_text
    assert "federated=True" in conversion_text
    assert "federated=False" in conversion_text
    assert '`train_script="client.py"`' in normalized_conversion
    assert '`recipe.add_client_file(str(SOURCE_DIR / "client.py"))`' in normalized_conversion
    assert "Reject absolute `task_script_path` values" in normalized_conversion
    assert "client import is not enough when an export separates server and client apps" in normalized_conversion
    # Exported app layout is authored once in conversion-workflow.md; the HF reference
    # points at it and states only which files the job asset must package.
    assert "For an exported-artifact target, exported app layout is owned by" in normalized_conversion
    assert "inspect the exported job root and enumerate the app directories" in normalized_conversion
    assert "`app/custom` for a unified export" in normalized_conversion
    assert "`app_server/custom` and each `app_<site>/custom`" in normalized_conversion
    assert "Do not reuse a path assumption from another export" in normalized_conversion
    assert "third-party class paths stay runtime dependencies" in normalized_conversion
    assert "Do not inspect `PTModel`, persistors, class loaders" in normalized_conversion
    assert "Adapt `../assets/client_with_eval.py`" in normalized_conversion
    assert "Adapt `../assets/server_model.py` and `../assets/job.py`" in normalized_conversion
    assert "same writable source directory" in normalized_conversion
    assert "rejects parent-traversal external-script paths" in normalized_conversion
    assert "inspecting NVFLARE implementation source" in normalized_conversion
    assert "flare.patch(trainer)" in client_template
    assert "def main(trainer_factory, *, evaluate_before_train=True)" in client_template
    assert "flare.init()" in client_template
    assert "torch.distributed" not in client_template
    assert "HfArgumentParser(dataclass_types, allow_abbrev=False)" in client_template
    assert "while flare.is_running()" in client_template
    assert "return model" in server_model_template
    assert '"class_path": "server_model.ServerModel"' in job_template
    assert 'recipe.add_server_file(str(SOURCE_DIR / "server_model.py"))' in job_template
    assert 'recipe.add_server_file(str(SOURCE_DIR / "model.py"))' in job_template
    assert 'recipe.add_client_file(str(SOURCE_DIR / "client.py"))' in job_template
    assert "set_per_site_config(recipe, per_site_config)" in job_template
    assert "site-specific train_script overrides are not supported" in job_template
    assert "../model.py" not in job_template
    assert "SimEnv(" in job_template
    assert "recipe.execute(" in job_template
    assert "PTModel" not in job_template
    assert (
        "client entry's actual argument mechanism and actual dataclass types in parse-only mode"
        in normalized_validation
    )
    assert "do not append an argument only in preflight that the recipe will not deliver" in normalized_validation
    assert "generated client uses `HfArgumentParser`" in validation_text
    assert "same project and framework dataclass types" in normalized_validation
    assert "When it preserves `argparse` or another parser" in normalized_validation
    assert "reject every unused argument" in normalized_validation
    assert "`HfArgumentParser.parse_args_into_dataclasses()` can raise `ValueError`" in shared_validation
    assert "the wrapper itself exits zero" in normalized_validation
    assert "must catch that exact `ValueError`" in normalized_validation
    assert "A wrapper that catches only `SystemExit` is invalid" in normalized_validation
    assert (
        "Do not call Client API lifecycle or round methods from a standalone Python preflight"
        in normalized_shared_validation
    )
    assert "Do not call `flare.init()`, `flare.patch()`, `flare.is_running()`" in normalized_validation
    assert "let the first bounded simulation validate runtime patch acceptance" in normalized_validation
    assert "same importable factory path and with the same local constructor arguments" in normalized_validation
    assert "state-dict key sets, shapes, and dtypes" in normalized_validation
    assert "require exact per-tensor equality or an equivalent stable state hash" in normalized_validation
    assert "checkpoint that omits a task head" in normalized_validation
    assert "missing/newly initialized without a deterministic reset" in normalized_validation
    assert "Do not first run an unconditional full-state equality assertion" in normalized_validation
    assert "two-process `torchrun` case" in normalized_validation
    assert "This section applies only to a preserved distributed multi-process launch" in normalized_state
    assert "do not add a rank argument to a standard single-process conversion" in normalized_state
    assert "public Client API owns global-rank resolution" in normalized_state
    assert "do not pass it as the FLARE rank" in normalized_state
    basic_mandatory = {item["id"]: item["description"] for item in basic_eval["mandatory_behavior"]}
    ddp_mandatory = {item["id"]: item["description"] for item in ddp_eval["mandatory_behavior"]}
    assert "same importable factory path and arguments" in basic_mandatory["explicit-server-model-config"]
    assert (
        "exact values or a stable state hash for checkpoint-loaded" in basic_mandatory["explicit-server-model-config"]
    )
    assert "missing or newly initialized parameters as schema-only" in basic_mandatory["explicit-server-model-config"]
    assert "no-unconditional-equality-for-newly-initialized-parameters" in {
        item["id"] for item in basic_eval["prohibited_behavior"]
    }
    assert "single-process-rankless-init" in basic_mandatory
    assert (
        "product-owned global-rank resolution and fail-fast rejection"
        in ddp_mandatory["initialize-distributed-before-patch"]
    )
    assert "no-generated-rank-resolution" in {item["id"] for item in ddp_eval["prohibited_behavior"]}
    assert (
        "observed launcher and product-resolved Client API ranks 0 and 1"
        in ddp_mandatory["rank-symmetric-trainer-loop"]
    )
    assert "Version-check only fields claimed to belong to a framework" in normalized_validation
    assert "project-defined subclass field" in normalized_validation
    assert "actual parser accepts it" in normalized_validation
    assert "reduced one-round topology smoke" in normalized_validation
    assert "full-model validation blocked" in normalized_validation
    assert "estimate server and concurrent client memory" in normalized_validation
    assert "Capability-check optional diagnostics such as `free` or `nvidia-smi`" in normalized_validation
    assert "capacity evidence is unavailable, not conversion failure" in normalized_validation
    assert "reported default `max_steps=10`" in normalized_skill
    assert "Resolve exactly one per-round budget and encode it in one place" in conversion_text
    assert "user-requested local steps become generated `TrainingArguments.max_steps`" in normalized_conversion
    assert "user-requested local epochs become generated" in normalized_conversion
    assert "bounded generated default `max_steps=10`" in normalized_conversion
    assert "Do not also pass the same value through patch `local_steps` or `local_epochs`" in normalized_conversion
    assert "requested budget appears once" in normalized_validation
    assert "whole-job target in its progress bar" in normalized_conversion
    assert "make at most one expensive real-model retry" in normalized_validation
    assert "do not write one-off AST, class-loader, persistor, Recipe-source" in normalized_validation
    assert "`python job.py --export --export-dir <runtime-dir>/job_config`" in normalized_shared_validation
    assert "Do not accept generated job-local `--export` or `--export-dir` arguments" in normalized_shared_validation
    assert "report it as a generated-code violation" in normalized_shared_validation
    assert "not automatically as a POSIX shell command" in normalized_recipe
    assert "default in-process Client API executor" in normalized_recipe
    assert "Do not import or call internal command-splitting helpers" in normalized_recipe
    assert "Do not import internal class loader helpers" in normalized_recipe
    assert "must not declare, parse, or branch on those arguments" in normalized_common
    assert "must import the Recipe API before parsing its own options" in normalized_common
    assert "`argparse.ArgumentParser(allow_abbrev=False)`" in normalized_common
    assert "does not use `parse_known_args()`" in normalized_common
    assert "Unknown and abbreviated local options must fail" in normalized_common
    assert "`ArgumentParser(allow_abbrev=False)`" in normalized_skill
    assert "strict `parse_args()`; do not use `parse_known_args()`" in normalized_skill
    assert "`recipe show` validates only the selected recipe's module, class" in normalized_recipe
    assert "It does not advertise other symbols from `nvflare.recipe`" in normalized_recipe
    assert "use `SimEnv` with `recipe.execute(...)`" in normalized_recipe
    assert "Do not guess or directly import additional recipe-adjacent symbols" in normalized_recipe
    assert "Do not replace a failed local public check with web search" in normalized_recipe
    assert "Run intentional rejection checks" in normalized_shared_validation
    assert "through an assertion wrapper" in normalized_shared_validation
    assert "expected child failure as a failed top-level validation command" in normalized_shared_validation
    assert 'Do not append `; echo "EXIT_CODE=$?"`' in normalized_shared_validation
    assert '`rc=$?; echo "EXIT_CODE=$rc"; exit "$rc"`' in normalized_shared_validation
    assert "Keep custom checks atomic" in normalized_shared_validation
    assert "do not combine partition, model-compatibility, metric, and artifact checks" in normalized_shared_validation
    assert "After the selected final run succeeds" in normalized_shared_validation
    assert "shared assertion-wrapper rule" in normalized_validation
    assert "typo and abbreviation rejection cases" in normalized_validation
    assert "explicit non-client entry parameter" in normalized_validation
    assert "same resolved local model path and cache configuration" in normalized_validation
    assert "Instantiate the adapted `server_model.ServerModel`" in validation_text
    assert "exact full-model key agreement only for full-model exchange" in normalized_validation
    for guide in (normalized_skill, normalized_validation):
        assert "`default` is the only active and trainable adapter" in guide
    assert 'status.active_adapters == ["default"]' in normalized_state
    assert 'status.requires_grad.get("default") is True' in normalized_state
    assert "get_peft_model_state_dict(model)" in normalized_validation
    assert '{(server_key_prefix or "") + key for key in get_peft_model_state_dict(model).keys()}' in normalized_skill
    assert "class_path`, train script, custom aggregator" in normalized_shared
    assert "Its name must exactly match one key delivered by the client" in normalized_recipe
    assert "Do not reduce simulator `num_threads` below the requested client count" in recipe_text
    assert "guessed concurrency settings" in normalized_recipe


def test_unified_export_packages_server_class_path_file_with_server_targeted_api(tmp_path):
    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe

    client_file = tmp_path / "client.py"
    model_file = tmp_path / "model.py"
    client_file.write_text("import model\n", encoding="utf-8")
    model_file.write_text("class SimpleNetwork:\n    pass\n", encoding="utf-8")

    recipe = FedAvgRecipe(
        name="unified_server_file_export",
        min_clients=2,
        num_rounds=1,
        model={"class_path": "model.SimpleNetwork", "args": {}},
        train_script=str(client_file),
    )
    recipe.add_server_file(str(model_file))

    export_root = tmp_path / "export"
    recipe.export(str(export_root))
    job_root = export_root / recipe.name

    assert (job_root / "app" / "custom" / "model.py").is_file()


def test_per_site_export_packages_server_class_path_file_with_server_targeted_api(tmp_path):
    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
    from nvflare.recipe import set_per_site_config

    client_file = tmp_path / "client.py"
    model_file = tmp_path / "model.py"
    client_file.write_text("import model\n", encoding="utf-8")
    model_file.write_text("class SimpleNetwork:\n    pass\n", encoding="utf-8")

    recipe = FedAvgRecipe(
        name="server_file_export",
        min_clients=2,
        num_rounds=1,
        model={"class_path": "model.SimpleNetwork", "args": {}},
        train_script=str(client_file),
    )
    set_per_site_config(recipe, {"site-1": {"train_args": ""}, "site-2": {"train_args": ""}})
    recipe.add_server_file(str(model_file))
    recipe.add_client_file(str(model_file), clients=["site-1", "site-2"])

    export_root = tmp_path / "export"
    recipe.export(str(export_root))
    job_root = export_root / recipe.name

    assert (job_root / "app_server" / "custom" / "model.py").is_file()
    assert (job_root / "app_site-1" / "custom" / "model.py").is_file()
    assert (job_root / "app_site-2" / "custom" / "model.py").is_file()


def test_pytorch_family_validation_and_custom_aggregation_metric_contracts():
    repo_root = Path(__file__).resolve().parents[4]
    validation_text = repo_root.joinpath("skills/nvflare-shared/references/validation-evidence.md").read_text(
        encoding="utf-8"
    )
    normalized_validation = " ".join(validation_text.split())

    assert "workflow-native metric evidence" in validation_text
    assert "FedAvg/FedOpt/FedProx/SCAFFOLD-style training workflows" in validation_text
    assert "For FedEval" in validation_text
    assert "Cyclic or Swarm workflows" in validation_text
    expected_metrics_artifact_rule = (
        "missing expected metrics artifact is a validation failure only if the selected job is expected to emit metrics"
    )
    assert expected_metrics_artifact_rule in normalized_validation
    assert "follow the converter's reporting step" in normalized_validation
    assert "skip missing-artifact recovery" in normalized_validation
    for framework in ("pytorch", "lightning"):
        skill = repo_root / "skills" / f"nvflare-convert-{framework}" / "SKILL.md"
        text = " ".join(skill.read_text(encoding="utf-8").split())
        assert (
            "metrics-and-artifact-reporting.md` only when expected metric artifacts are missing or inconsistent" in text
        )

    eval_root = repo_root / "skills"
    for skill_name, case_id in {
        "nvflare-convert-pytorch": "pytorch-convert-custom-aggregation",
        "nvflare-convert-lightning": "lightning-convert-custom-aggregation",
        "nvflare-convert-huggingface": "huggingface-convert-custom-aggregation",
    }.items():
        suite = json.loads((eval_root / skill_name / "evals" / "evals.json").read_text(encoding="utf-8"))
        case = next(item for item in suite["evals"] if item["id"] == case_id)
        behavior_ids = {item["id"] for item in case["nvflare"]["mandatory_behavior"]}
        assertions_text = " ".join(case["assertions"])

        assert "custom-aggregator-preserves-metrics" in behavior_ids
        assert "custom-aggregator-missing-metrics-visible" in behavior_ids
        assert "finite numeric and boolean client metrics" in assertions_text
        assert "publishing a partial metric average" in assertions_text
