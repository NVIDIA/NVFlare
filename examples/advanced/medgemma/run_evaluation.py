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
"""
Evaluate MedGemma before and after fine-tuning on CRC-VAL-HE-7K.

Adapted from the Google Health MedGemma Hugging Face fine-tuning notebook:
https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from data_utils import (
    DEFAULT_EVAL_DATASET_DIR,
    DEFAULT_MODEL_NAME_OR_PATH,
    TISSUE_CLASSES,
    collect_image_records,
    sample_records,
)
from inference_utils import load_model_and_processor, predict_labels
from PIL import Image


def _abs_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _log_progress(message: str) -> None:
    print(message, flush=True)


def _load_eval_records(dataset_dir: str, max_samples: int | None, seed: int):
    records = collect_image_records(dataset_dir)
    return sample_records(records, max_samples=max_samples, seed=seed)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[str] = TISSUE_CLASSES,
) -> dict:
    """Compute overall accuracy, per-class precision/recall/F1, and macro averages.

    Predictions outside ``0..len(labels)-1`` (such as ``-1`` for unparsed outputs)
    are counted as false negatives for their ground-truth class and tracked in ``unparsed``.
    Macro averages are computed over classes that appear in ``y_true`` or ``y_pred``
    (``support > 0`` or ``fp > 0``), which equals the 9-class mean when all classes are
    present and avoids diluting scores on small ``--max_samples`` subsets.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Mismatched prediction and reference lengths: {len(y_pred)} vs {len(y_true)}.")

    num_classes = len(labels)
    total = len(y_true)
    correct = 0
    unparsed = 0
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    support = [0] * num_classes

    for ref, pred in zip(y_true, y_pred):
        if 0 <= ref < num_classes:
            support[ref] += 1
        if pred < 0 or pred >= num_classes:
            unparsed += 1
            if 0 <= ref < num_classes:
                fn[ref] += 1
            continue
        if pred == ref:
            correct += 1
            tp[ref] += 1
        else:
            fp[pred] += 1
            if 0 <= ref < num_classes:
                fn[ref] += 1

    per_class = []
    for class_idx, label_name in enumerate(labels):
        c_tp = tp[class_idx]
        c_fp = fp[class_idx]
        c_fn = fn[class_idx]
        precision = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        recall = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class.append(
            {
                "index": class_idx,
                "label": label_name,
                "support": support[class_idx],
                "tp": c_tp,
                "fp": c_fp,
                "fn": c_fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    accuracy = correct / total if total else 0.0
    present_classes = [item for item in per_class if item["support"] > 0 or item["fp"] > 0]
    num_present = len(present_classes)
    macro_precision = sum(item["precision"] for item in present_classes) / num_present if num_present else 0.0
    macro_recall = sum(item["recall"] for item in present_classes) / num_present if num_present else 0.0
    macro_f1 = sum(item["f1"] for item in present_classes) / num_present if num_present else 0.0

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "unparsed": unparsed,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def format_classification_report(title: str, metrics: dict) -> str:
    """Format a readable per-class precision/recall/F1 table for console output."""
    per_class = metrics["per_class"]
    label_width = max((len(item["label"]) for item in per_class), default=5)
    label_width = max(label_width, len("Class"))
    header = f"{'Class':<{label_width}}  {'Support':>7}  {'Precision':>9}  {'Recall':>8}  {'F1':>8}"
    lines = [
        f"\n{title} per-class metrics",
        header,
        "-" * len(header),
    ]
    for item in per_class:
        lines.append(
            f"{item['label']:<{label_width}}  {item['support']:>7d}  "
            f"{item['precision']:>9.4f}  {item['recall']:>8.4f}  {item['f1']:>8.4f}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'Macro average':<{label_width}}  {metrics['total']:>7d}  "
        f"{metrics['macro_precision']:>9.4f}  {metrics['macro_recall']:>8.4f}  {metrics['macro_f1']:>8.4f}"
    )
    return "\n".join(lines)


def _evaluate_model(
    label: str,
    model_path: str,
    base_model: str,
    dataset_dir: str,
    device: str,
    records: list[dict],
    max_new_tokens: int,
    show_examples: int,
    progress_interval: int,
    batch_size: int,
) -> dict:
    _log_progress(f"\nEvaluating {label}: {model_path}")
    model, processor = load_model_and_processor(model_path=model_path, base_model=base_model, device=device)

    predictions = []
    references = []
    correct = 0
    unparsed = 0
    total = len(records)
    progress_interval = max(1, progress_interval)
    batch_size = max(1, batch_size)

    for start_idx in range(0, total, batch_size):
        batch_records = records[start_idx : start_idx + batch_size]
        batch_images = []
        for record in batch_records:
            with Image.open(os.path.join(dataset_dir, record["image"])) as image_file:
                batch_images.append(image_file.convert("RGB"))

        batch_results = predict_labels(
            model=model,
            processor=processor,
            images=batch_images,
            max_new_tokens=max_new_tokens,
        )

        for offset, (record, (response_text, predicted_index, predicted_label)) in enumerate(
            zip(batch_records, batch_results),
            start=1,
        ):
            idx = start_idx + offset
            predictions.append(predicted_index)
            references.append(record["label"])
            if predicted_index == record["label"]:
                correct += 1
            if predicted_index < 0:
                unparsed += 1

            if idx <= show_examples:
                print(f"--- {label} sample {idx} ---")
                print(f"Ground truth: {record['label_name']}")
                print(f"Prediction:   {predicted_label}")
                print(f"Raw output:   {response_text[:240]}{'...' if len(response_text) > 240 else ''}")

            should_log_progress = idx == 1 or idx == total or idx % progress_interval == 0
            if should_log_progress:
                _log_progress(
                    f"{label} progress: {idx}/{total} ({100.0 * idx / total:.1f}%) "
                    f"correct_so_far={correct} unparsed={unparsed}"
                )

    return compute_classification_metrics(y_true=references, y_pred=predictions)


def define_parser(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Evaluate MedGemma accuracy, per-class recall, and Macro-F1 before and after fine-tuning."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=f"./{DEFAULT_EVAL_DATASET_DIR}",
        help="Path to the extracted CRC-VAL-HE-7K directory (default: ./CRC-VAL-HE-7K).",
    )
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=DEFAULT_MODEL_NAME_OR_PATH,
        help="Base model path or ID used for the before-fine-tuning evaluation.",
    )
    parser.add_argument(
        "--tuned_model_path",
        type=str,
        required=True,
        help="Fine-tuned adapter directory or NVFlare FL_global_model.pt path used for the after-fine-tuning evaluation.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=DEFAULT_MODEL_NAME_OR_PATH,
        help="Base MedGemma model ID used when loading adapter-only tuned checkpoints.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=1000,
        help=(
            "Maximum evaluation samples (0 = full dataset). The notebook uses 1000 by default (default: 1000). "
            "Macro metrics average over classes present in the evaluated subset."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed for evaluation subset selection.")
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=40,
        help="Maximum generated tokens per sample (default: 40).",
    )
    parser.add_argument("--device", type=str, default="cuda", help='Target device, e.g. "cuda" or "cpu".')
    parser.add_argument(
        "--show_examples",
        type=int,
        default=0,
        help="Number of qualitative examples to print per model before the summary metrics (default: 0).",
    )
    parser.add_argument(
        "--progress_interval",
        type=int,
        default=25,
        help="Print evaluation progress every N samples for each model (default: 25).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for batched generation during evaluation (default: 4).",
    )
    parser.add_argument(
        "--finetune_only",
        action="store_true",
        help="Skip the base-model pass and evaluate only the fine-tuned checkpoint.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save evaluation metrics (including per-class precision/recall/F1 and Macro-F1) as JSON.",
    )
    return parser.parse_args(argv)


def main():
    args = define_parser()

    dataset_dir = _abs_path(args.dataset_dir)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_dir}. "
            "Download CRC-VAL-HE-7K first, for example via `python download_data.py --include_eval`."
        )

    records = _load_eval_records(dataset_dir=dataset_dir, max_samples=args.max_samples, seed=args.seed)
    if not records:
        print("No evaluation samples found.")
        return 1
    print(f"Using {len(records)} evaluation sample(s) from {dataset_dir}")

    base_metrics = None
    if args.finetune_only:
        print("Skipping base model evaluation (--finetune_only).")
    else:
        base_metrics = _evaluate_model(
            label="Base model",
            model_path=args.base_model_path,
            base_model=args.base_model,
            dataset_dir=dataset_dir,
            device=args.device,
            records=records,
            max_new_tokens=args.max_new_tokens,
            show_examples=args.show_examples,
            progress_interval=args.progress_interval,
            batch_size=args.batch_size,
        )
    tuned_metrics = _evaluate_model(
        label="Fine-tuned model",
        model_path=args.tuned_model_path,
        base_model=args.base_model,
        dataset_dir=dataset_dir,
        device=args.device,
        records=records,
        max_new_tokens=args.max_new_tokens,
        show_examples=args.show_examples,
        progress_interval=args.progress_interval,
        batch_size=args.batch_size,
    )

    print("\nEvaluation summary")
    if base_metrics is not None:
        print(
            f"Base model:       accuracy={base_metrics['accuracy']:.4f} "
            f"({base_metrics['correct']}/{base_metrics['total']}), "
            f"macro_f1={base_metrics['macro_f1']:.4f}, "
            f"macro_recall={base_metrics['macro_recall']:.4f}, "
            f"unparsed={base_metrics['unparsed']}"
        )
    print(
        f"Fine-tuned model: accuracy={tuned_metrics['accuracy']:.4f} "
        f"({tuned_metrics['correct']}/{tuned_metrics['total']}), "
        f"macro_f1={tuned_metrics['macro_f1']:.4f}, "
        f"macro_recall={tuned_metrics['macro_recall']:.4f}, "
        f"unparsed={tuned_metrics['unparsed']}"
    )
    if base_metrics is not None:
        print(
            f"Delta:            accuracy={tuned_metrics['accuracy'] - base_metrics['accuracy']:+.4f}, "
            f"macro_f1={tuned_metrics['macro_f1'] - base_metrics['macro_f1']:+.4f}, "
            f"macro_recall={tuned_metrics['macro_recall'] - base_metrics['macro_recall']:+.4f}"
        )

    if base_metrics is not None:
        print(format_classification_report("Base model", base_metrics))
    print(format_classification_report("Fine-tuned model", tuned_metrics))

    if args.output_json:
        output_path = _abs_path(args.output_json)
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        payload = {
            "dataset_dir": dataset_dir,
            "base_model_path": args.base_model_path,
            "tuned_model_path": args.tuned_model_path,
            "adapter_base_model": args.base_model,
            "seed": args.seed,
            "max_samples": args.max_samples,
            "num_samples": len(records),
            "base_model": base_metrics,
            "tuned_model": tuned_metrics,
        }
        with open(output_path, "w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, indent=2)
        print(f"\nSaved evaluation metrics JSON to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
