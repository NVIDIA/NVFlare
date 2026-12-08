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

"""Plot matched final audits; run directly to regenerate the README figure from its CSV."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def plot(rows, output):
    final = {row["variant"]: row for row in rows if row["stage"] == "global_model"}
    variants = (
        ("without-trap", "Without TRAP (weight 0)", "#626c76", "o"),
        ("with-trap", "With TRAP (weight 0.5)", "#168275", "D"),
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
            "Chance 0.5; toward 1 = stronger attack",
            1,
        ),
        (("completion_ce",), ("",), "Completion CE", "Lower is better", 1),
        (("completion_token_accuracy",), ("",), "Token accuracy (%)", "Higher is better", 100),
    )
    for ax, (keys, labels, title, subtitle, scale) in zip(axes, panels):
        for index, (variant, _, color, marker) in enumerate(variants):
            for position, key in enumerate(keys):
                value = float(final[variant][key]) * scale
                y = position + (-0.16 if index == 0 else 0.16)
                ax.scatter(value, y, color=color, marker=marker, s=80, zorder=3)
                label = f"{value:.2f}" if scale == 100 else f"{value:.3f}"
                ax.annotate(
                    label,
                    (value, y),
                    xytext=(0, 10 if index == 0 else -17),
                    textcoords="offset points",
                    ha="center",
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
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.87), ncol=2, frameon=False)
    fig.suptitle("With and without TRAP: final global audits", y=0.98, fontsize=19, fontweight="bold")
    fig.text(0.52, 0.89, "Pythia-70M · two clients, two rounds · seed 17 · H100", ha="center", color="#4c5863")
    fig.text(0.09, 0.14, "Same initialization, reference and final cohort: 16 members + 16 nonmembers.", fontsize=11)
    fig.text(
        0.09,
        0.07,
        "One small synthetic pair; no tuning or uncertainty estimate. TRAP has no DP guarantee.",
        fontsize=10,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "audit-example.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plot(rows, directory / "audit-example.png")


if __name__ == "__main__":
    main()
