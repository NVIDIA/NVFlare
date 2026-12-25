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

"""Prepare the original credit card fraud experiment from a local ULB CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np


def split_records(source):
    with source.open(newline="") as stream:
        header = next(csv.reader(stream))
        if header != ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]:
            raise ValueError("Expected the ULB creditcard.csv columns Time, V1 through V28, Amount and Class")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2, quotechar='"')

    if rows.shape[1] != len(header) or not np.isin(rows[:, -1], [0, 1]).all():
        raise ValueError("Expected 30 features and a binary Class label for each payment")

    # Preserve the original course split. Put the label first for the loaders,
    # group positives before negatives and use the same seeded 20% test split.
    rows = np.roll(rows, 1, axis=1)
    rows = np.vstack((rows[rows[:, 0] == 1], rows[rows[:, 0] == 0]))
    order = np.random.RandomState(77).permutation(len(rows))
    test_size = int(np.ceil(0.2 * len(rows)))
    test = rows[order[:test_size]]
    remaining = rows[order[test_size:]]
    boundary = int(0.8 * len(remaining))
    return remaining[:boundary], remaining[boundary:], test


def write_split(folder, train, valid):
    folder.mkdir(parents=True)
    for name, data in [("train", train), ("valid", valid)]:
        np.savetxt(folder / f"{name}.csv", data, delimiter=",", fmt="%.17g")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="Path to the original creditcard.csv file")
    parser.add_argument("output", type=Path, help="New directory for the split files")
    args = parser.parse_args()
    train, valid, test = split_records(args.csv)
    args.output.mkdir(parents=True)
    print(f"Training {len(train)}, validation {len(valid)}, test {len(test)}")
    write_split(args.output / "base_xgb_data", train, valid)
    np.savetxt(args.output / "test.csv", test, delimiter=",", fmt="%.17g")

    # Horizontal clients have disjoint training rows and the same validation set.
    size = len(train) // 3
    for site, rows in enumerate([train[:size], train[size : 2 * size], train[2 * size :]], start=1):
        write_split(args.output / "horizontal_xgb_data" / f"site-{site}", rows, valid)
        print(f"Horizontal site-{site} training shape {rows.shape}")

    # Vertical clients have aligned rows. Only site-1 has the label column.
    for site, columns in enumerate([slice(0, 12), slice(12, 21), slice(21, 31)], start=1):
        write_split(args.output / "vertical_xgb_data" / f"site-{site}", train[:, columns], valid[:, columns])
        print(f"Vertical site-{site} training shape {train[:, columns].shape}")


if __name__ == "__main__":
    main()
