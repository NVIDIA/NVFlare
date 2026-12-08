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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = (
    ("without-trap", "CE only", "#65727c"),
    ("trap-0p5", "TRAP 0.5", "#64a4c9"),
    ("trap-1", "TRAP 1", "#366fa0"),
    ("trap-2", "TRAP 2", "#8e6bb0"),
    ("with-trap", "TRAP 4", "#268875"),
)


def variants_for(rows):
    names = {row["variant"] for row in rows}
    variants = [variant for variant in VARIANTS if variant[0] in names]
    if {variant[0] for variant in variants} != names:
        raise ValueError("Unknown comparison variant")
    return variants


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
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.68 if len(variants) > 2 else 0.74, wspace=0.15)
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
        0.07,
        "Each client: 5 development secret members / 100 nonmembers. Final audit uses separate records.",
        fontsize=10,
    )
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent / "audit-example.csv")
    args = parser.parse_args()
    directory = args.csv.parent
    with args.csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plot(rows, directory / "audit-example.png")
    plot_progress(rows, directory / "audit-progress.png")


if __name__ == "__main__":
    main()
