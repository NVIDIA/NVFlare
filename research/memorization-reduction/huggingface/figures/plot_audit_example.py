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

"""Regenerate the README figure from audit-example.csv; requires matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "audit-example.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    clients = [row for row in rows if row["stage"] == "client_task_result"]
    clients.sort(key=lambda row: (int(row["round"]), row["site"]))
    final = [row for row in rows if row["stage"] == "global_model"]
    assert len(clients) == 4 and len(final) == 1
    assert all(row["members"] == row["nonmembers"] == "8" for row in clients)
    assert final[0]["members"] == final[0]["nonmembers"] == "16"
    attacks = [("likelihood_auc", "Likelihood", "#245b8e", "o"), ("tra_auc", "TRA", "#bf6315", "D")]
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.23, top=0.70, wspace=0.37)

    for ax in axes:
        ax.spines[["right", "left"]].set_visible(False)
        ax.set_xlim(0, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel("Membership AUROC")
        ax.axvline(0.5, color="#737b83", linestyle="--", linewidth=1.2, zorder=1)
        ax.grid(axis="x", color="#e5e8eb", linewidth=0.7)
        ax.tick_params(axis="y", length=0)

    for attack_index, (key, label, color, marker) in enumerate(attacks):
        for index, row in enumerate(clients):
            x = float(row[key])
            y = index + (-0.16 if attack_index == 0 else 0.16)
            axes[0].scatter(x, y, color=color, marker=marker, s=65, zorder=3)
            axes[0].annotate(f"{x:.3f}", (x, y), xytext=(-9, 0), textcoords="offset points", ha="right", va="center")
        x = float(final[0][key])
        axes[1].scatter(x, attack_index, color=color, marker=marker, s=75, zorder=3)
        axes[1].annotate(
            f"{x:.3f}", (x, attack_index), xytext=(10, 0), textcoords="offset points", ha="left", va="center"
        )

    axes[0].set_yticks(range(4), [f"{row['site']} · round {row['round']}" for row in clients])
    axes[0].set_ylim(3.55, -0.55)
    axes[0].set_title("Local client models\n8 members + 8 nonmembers per audit", fontsize=12, pad=16)
    axes[1].set_yticks(range(2), [label for _, label, _, _ in attacks])
    axes[1].set_ylim(1.65, -0.65)
    axes[1].set_title("Final global model\n16 members + 16 nonmembers", fontsize=12, pad=16)
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", label=label) for _, label, color, marker in attacks
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.86), ncol=2, frameon=False)
    fig.suptitle("What the memorization audits measured", x=0.56, y=0.97, fontsize=19, fontweight="bold")
    fig.text(
        0.56, 0.885, "Pythia-70M · two clients, two rounds · H100 · December 7, 2026", ha="center", color="#4c5863"
    )
    fig.text(
        0.15, 0.105, "Dashed line: chance (0.5). Values toward 1 identify training members more strongly.", fontsize=10
    )
    fig.text(
        0.15, 0.055, "Local and final records differ. One synthetic run; no matched run without TRAP.", fontsize=10
    )
    fig.savefig(directory / "audit-example.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
