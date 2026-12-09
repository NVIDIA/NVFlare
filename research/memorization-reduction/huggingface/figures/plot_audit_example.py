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

"""Regenerate the mixed-task walkthrough's aggregate PNG and PDF figures."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {0.0: "#65727c", 0.5: "#64a4c9", 1.0: "#366fa0", 2.0: "#8e6bb0", 4.0: "#268875"}


def variants_for(rows):
    weights = {}
    for row in rows:
        name, weight = row["variant"], float(row["trap_weight"])
        if not math.isfinite(weight) or weight < 0 or weights.get(name, weight) != weight:
            raise ValueError("Invalid or conflicting comparison weight")
        weights[name] = weight
    return [
        (
            name,
            "CE only" if weight == 0 else "TRAP " + str(weight).removesuffix(".0"),
            COLORS.get(weight, plt.get_cmap("tab10")(index % 10)),
        )
        for index, (name, weight) in enumerate(sorted(weights.items(), key=lambda item: item[1]))
    ]


def save(fig, output):
    fig.savefig(output, dpi=180, facecolor="white")
    fig.savefig(Path(output).with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot(rows, output):
    final = {r["variant"]: r for r in rows if r["stage"] == "global_model"}
    variants = variants_for(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.27, top=0.70, wspace=0.35)
    panels = (
        ("field_accuracy", "Extraction field accuracy", True),
        ("record_accuracy", "Whole-record accuracy", True),
        ("tra_nauc", "Secret membership leakage (TRA)", False),
    )
    for ax, (metric, title, percent) in zip(axes, panels):
        for i, (variant, label, color) in enumerate(variants):
            value = float(final[variant][metric]) * (100 if percent else 1)
            ax.bar(i, value, color=color, width=0.55)
            ax.text(
                i, value + (2 if percent else 0.02), f"{value:.2f}" + ("%" if percent else ""), ha="center", fontsize=9
            )
        ax.set_xticks(range(len(variants)), [v[1] for v in variants], fontsize=9)
        ax.set_ylim(0, 110 if percent else 1.1)
        ax.set_title(
            title + "\n" + ("Higher is better" if percent else "nAUC: 0 = chance, 1 = separation"), fontsize=11
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    title = "Exploratory TRAP strength comparison" if len(variants) > 2 else "Useful extraction and rare-secret leakage"
    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.86, "Pythia-70M · two clients · seed 29 · validation-selected checkpoints", ha="center")
    epochs = "; ".join(
        f"{label}: {final[name]['selected_epoch']}/{final[name]['completed_rounds']}" for name, label, _ in variants
    )
    fig.text(0.5, 0.79, "Selected/completed epochs — " + epochs, ha="center", fontsize=9)
    fig.text(
        0.07, 0.13, "Utility: 198 unseen extraction dossiers. Leakage: 10 secret members / 200 nonmembers.", fontsize=10
    )
    fig.text(
        0.07,
        0.06,
        "One synthetic seed; no uncertainty estimate. TRAP has no differential-privacy guarantee.",
        fontsize=10,
    )
    save(fig, output)


def plot_progress(rows, output):
    variants = variants_for(rows)
    final = {r["variant"]: r for r in rows if r["stage"] == "global_model"}
    audit_rounds = sorted({int(r["round"]) + 1 for r in rows if r["stage"] == "client_task_result"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.36, top=0.73 if len(variants) > 2 else 0.79, wspace=0.15)
    for ax, attack in zip(axes, ("likelihood", "tra")):
        for variant, label, color in variants:
            for site, style in (("site-1", "-"), ("site-2", "--")):
                selected = sorted(
                    (
                        r
                        for r in rows
                        if r["stage"] == "client_task_result" and r["variant"] == variant and r["site"] == site
                    ),
                    key=lambda r: int(r["round"]),
                )
                ax.plot(
                    [int(r["round"]) + 1 for r in selected],
                    [float(r[f"{attack}_nauc"]) for r in selected],
                    linestyle=style,
                    marker="o",
                    color=color,
                    label=f"{label}, {site}",
                )
        ax.set_title(attack.upper() if attack == "tra" else "Likelihood")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Completed rounds (scheduled client audits)")
        ax.set_xticks(audit_rounds)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Secret membership nAUC")
    fig.suptitle("Client audits retain individual leakage trajectories", y=0.98, fontsize=16)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.9),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.08,
        0.23,
        "Audits after rounds 1, 6, 11, ...; intervening rounds are intentionally not audited.",
        fontsize=9,
    )
    fig.text(
        0.08,
        0.18,
        "Early stopping can end training before the next audit; lines only connect measured points.",
        fontsize=9,
    )
    completed = "; ".join(f"{label}: {final[name]['completed_rounds']}" for name, label, _ in variants)
    fig.text(0.08, 0.13, "Rounds trained - " + completed, fontsize=9)
    fig.text(
        0.08,
        0.06,
        "Each client: 5 development secret members / 100 nonmembers. Final audit uses separate records.",
        fontsize=9,
    )
    save(fig, output)


def plot_strengths(rows, output):
    """Connect observed global-model results at their actual numeric weights."""
    final = sorted((row for row in rows if row["stage"] == "global_model"), key=lambda row: float(row["trap_weight"]))
    weights = [float(row["trap_weight"]) for row in final]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.30, top=0.73, wspace=0.25)
    panels = (
        (
            (
                ("field_accuracy", "Field accuracy", "#366fa0", "o"),
                ("record_accuracy", "Whole-record accuracy", "#268875", "s"),
            ),
            "Useful extraction accuracy",
            "Accuracy (%) · higher is better",
            100,
        ),
        (
            (("likelihood_nauc", "Likelihood", "#8e6bb0", "o"), ("tra_nauc", "TRA", "#b86525", "s")),
            "Secret membership leakage",
            "nAUC · lower is better",
            1,
        ),
    )
    for ax, (series, title, ylabel, scale) in zip(axes, panels):
        for metric, label, color, marker in series:
            ax.plot(
                weights,
                [scale * float(row[metric]) for row in final],
                label=label,
                color=color,
                marker=marker,
                linewidth=2,
                markersize=6,
            )
        ax.set_xticks(weights, [str(weight).removesuffix(".0") for weight in weights])
        ax.set_xlabel("TRAP weight (0 = CE only)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=13, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, loc="lower left" if scale == 100 else "upper right", fontsize=9)
    # A clearly labeled detail scale makes the small utility differences visible.
    lower = min(100 * float(row[key]) for row in final for key in ("field_accuracy", "record_accuracy"))
    axes[0].set_ylim(max(0, 5 * (lower // 5)), 100.5)
    axes[1].set_ylim(0, 1.05)
    fig.suptitle("Exploratory TRAP strength comparison", fontsize=18, fontweight="bold", y=0.97)
    fig.text(0.5, 0.86, "Final validation-selected global models · Pythia-70M · two clients · seed 29", ha="center")
    fig.text(
        0.07, 0.17, "Utility: 198 unseen extraction dossiers. Leakage: 10 secret members / 200 nonmembers.", fontsize=10
    )
    fig.text(
        0.07,
        0.11,
        "Lines connect observations; intermediate weights were not evaluated. Accuracy axis is zoomed.",
        fontsize=10,
    )
    fig.text(
        0.07,
        0.05,
        "One seed; no uncertainty estimate or differential-privacy guarantee. Selected epochs differ by weight.",
        fontsize=10,
    )
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).resolve().parent / "audit-example.csv",
        help="Aggregate CSV from your comparison directory (default: published example results)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Fresh directory for plots; never overwrite results"
    )
    parser.add_argument(
        "--strength-lines", action="store_true", help="Write a global comparison as audit-strength-lines PNG/PDF"
    )
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    directory = args.output_dir
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {directory}. Choose a fresh --output-dir.")
    if args.strength_lines:
        plot_strengths(rows, directory / "audit-strength-lines.png")
        return
    plot(rows, directory / "audit-example.png")
    plot_progress(rows, directory / "audit-progress.png")


if __name__ == "__main__":
    main()
