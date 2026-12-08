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

"""Plot matched final and client audits; run directly to regenerate the README figures from their CSV."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def plot(rows, output):
    final = {row["variant"]: row for row in rows if row["stage"] == "global_model"}
    variants = (
        ("without-trap", "Without TRAP (weight 0)", "#626c76", "o"),
        ("with-trap", "TRAP weight 0.5", "#49a697", "^"),
        ("strong-trap", "TRAP weight 2", "#145d85", "D"),
    )
    assert set(final) == {name for name, _, _, _ in variants}
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.29, top=0.68, wspace=0.48)
    panels = (
        (
            ("likelihood_auc", "tra_auc"),
            ("Likelihood", "TRA"),
            "Membership AUROC",
            "Chance 0.5; either extreme separates records",
            1,
        ),
        (("completion_ce",), ("",), "Completion CE", "Lower is better", 1),
        (("completion_token_accuracy",), ("",), "Token accuracy (%)", "Higher is better", 100),
    )
    for ax, (keys, labels, title, subtitle, scale) in zip(axes, panels):
        for index, (variant, _, color, marker) in enumerate(variants):
            for position, key in enumerate(keys):
                value = float(final[variant][key]) * scale
                y = position + (index - 1) * 0.22
                ax.scatter(value, y, color=color, marker=marker, s=80, zorder=3)
                label = f"{value:.2f}" if scale == 100 else f"{value:.3f}"
                ax.annotate(
                    label,
                    (value, y),
                    xytext=(-9, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=10,
                )
        ax.set_yticks(range(len(keys)), labels)
        ax.set_ylim(len(keys) - 0.4, -0.6)
        ax.set_title(f"{title}\n{subtitle}", fontsize=11, pad=15)
        ax.grid(axis="x", color="#e5e8eb")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(0, 1.04)
    axes[0].set_xticks([0, 0.5, 1])
    axes[0].axvline(0.5, color="#737b83", linestyle="--", linewidth=1.2)
    axes[1].set_xlim(0, max(float(r["completion_ce"]) for r in final.values()) * 1.25)
    axes[2].set_xlim(0, 100)
    axes[2].set_xticks([0, 25, 50, 75, 100])
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", label=label) for _, label, c, m in variants]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.87), ncol=3, frameon=False)
    fig.suptitle("With and without TRAP: final global audits", y=0.98, fontsize=19, fontweight="bold")
    rounds = int(next(iter(final.values()))["round"]) + 1
    fig.text(0.52, 0.89, f"Pythia-70M · two clients · {rounds} rounds · seed 17", ha="center", color="#4c5863")
    fig.text(0.09, 0.14, "Same initialization, reference and final cohort: 16 members + 16 nonmembers.", fontsize=11)
    fig.text(
        0.09,
        0.07,
        "One seed; tiny synthetic cohorts; no uncertainty estimate. TRAP has no DP guarantee.",
        fontsize=10,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_progress(rows, output):
    """Keep individual client trajectories visible; opposite attack directions must not cancel."""
    groups = defaultdict(list)
    for row in rows:
        if row["stage"] == "client_task_result":
            groups[(row["variant"], int(row["round"]))].append(row)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.15, top=0.79, hspace=0.35, wspace=0.23)
    variants = (
        ("without-trap", "Without TRAP", "#626c76"),
        ("with-trap", "TRAP weight 0.5", "#49a697"),
        ("strong-trap", "TRAP weight 2", "#145d85"),
    )
    metrics = (
        ("likelihood_auc", "Likelihood AUROC"),
        ("tra_auc", "TRA AUROC"),
        ("completion_ce", "Completion CE"),
        ("completion_token_accuracy", "Completion token accuracy"),
    )
    for ax, (metric, title) in zip(axes.flat, metrics):
        for variant, label, color in variants:
            rounds = sorted(round_ for name, round_ in groups if name == variant)
            for site, style in (("site-1", "-"), ("site-2", "--")):
                values = []
                for round_ in rounds:
                    reports = [row for row in groups[(variant, round_)] if row["site"] == site]
                    assert len(reports) == 1
                    values.append(float(reports[0][metric]))
                ax.plot(
                    [r + 1 for r in rounds],
                    values,
                    color=color,
                    label=label if site == "site-1" else None,
                    linestyle=style,
                    linewidth=1.8,
                )
        ax.set_title(title, fontsize=12)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if metric.endswith("auc"):
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="#999999", linestyle="--", linewidth=1)
        elif metric == "completion_token_accuracy":
            ax.set_ylim(0, 1)
    for ax in axes[-1]:
        ax.set_xlabel("Completed FedAvg rounds")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.extend([Line2D([], [], color="#444444", linestyle=style) for style in ("-", "--")])
    labels.extend(["site-1", "site-2"])
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.91), ncol=5, frameon=False)
    fig.suptitle("What the client audits show during training", y=0.99, fontsize=18, fontweight="bold")
    fig.text(
        0.53,
        0.925,
        "Individual client audits each round; chance AUROC is 0.5, either extreme separates records",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.10, 0.045, "Each client: 8 members + 8 nonmembers. Final global audits use separate records.", fontsize=10
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "audit-example.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plot(rows, directory / "audit-example.png")
    plot_progress(rows, directory / "audit-progress.png")


if __name__ == "__main__":
    main()
