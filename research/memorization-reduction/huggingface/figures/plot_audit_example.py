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

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = (("without-trap", "CE only", "#65727c"), ("with-trap", "TRAP (weight 4)", "#268875"))


def save(fig, output):
    fig.savefig(output, dpi=180, facecolor="white")
    fig.savefig(Path(output).with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot(rows, output):
    final = {r["variant"]: r for r in rows if r["stage"] == "global_model"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.27, top=0.70, wspace=0.35)
    panels = (
        ("field_accuracy", "Extraction field accuracy", True),
        ("record_accuracy", "Whole-record accuracy", True),
        ("tra_nauc", "Secret membership leakage (TRA)", False),
    )
    for ax, (metric, title, percent) in zip(axes, panels):
        for i, (variant, label, color) in enumerate(VARIANTS):
            value = float(final[variant][metric]) * (100 if percent else 1)
            ax.bar(i, value, color=color, width=0.55)
            ax.text(
                i, value + (2 if percent else 0.02), f"{value:.2f}" + ("%" if percent else ""), ha="center", fontsize=11
            )
        ax.set_xticks([0, 1], [v[1] for v in VARIANTS])
        ax.set_ylim(0, 110 if percent else 1.1)
        ax.set_title(
            title + "\n" + ("Higher is better" if percent else "nAUC: 0 = chance, 1 = separation"), fontsize=11
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle("Useful extraction and rare-secret leakage", fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.86, "Pythia-70M · two clients · seed 29 · validation-selected checkpoints", ha="center")
    epochs = "; ".join(
        f"{label}: epoch {final[name]['selected_epoch']} of {final[name]['completed_rounds']}"
        for name, label, _ in VARIANTS
    )
    fig.text(0.5, 0.79, epochs, ha="center", fontsize=10)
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
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.74, wspace=0.15)
    for ax, attack in zip(axes, ("likelihood", "tra")):
        for variant, label, color in VARIANTS:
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
    directory = Path(__file__).resolve().parent
    with (directory / "audit-example.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plot(rows, directory / "audit-example.png")
    plot_progress(rows, directory / "audit-progress.png")


if __name__ == "__main__":
    main()
