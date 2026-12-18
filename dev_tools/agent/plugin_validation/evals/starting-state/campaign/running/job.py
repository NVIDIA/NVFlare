# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay this archived candidate on the supplied synthetic classification scores."""

import json
import sys
from pathlib import Path

THRESHOLD = 0.5

if __name__ == "__main__":
    observations = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    hits = sum((score >= THRESHOLD) == label for score, label in observations)
    print(json.dumps({"test_accuracy": hits / len(observations)}))
