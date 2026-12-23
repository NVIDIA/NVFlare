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

import torch

VOCAB = "visit see new york san jose lake city west bay today please".split()
TAGS = ("O", "B-PLACE", "I-PLACE")


def batch(site, evaluation=False):
    # Every word occupies one position, so the word tags and token labels align.
    places = {"site-1": ("new york", "lake city"), "site-2": ("san jose", "west bay")}
    names = places[site]
    if evaluation:
        texts = [f"please see {name}" for name in names]
        tags = [[0, 0, 1, 2]] * len(names)
    else:
        texts = [f"visit {name} today" for name in names] + [f"please visit {name}" for name in names]
        tags = [[0, 1, 2, 0]] * len(names) + [[0, 0, 1, 2]] * len(names)
    ids = [[VOCAB.index(word) for word in line.split()] for line in texts]
    return torch.tensor(ids), torch.tensor(tags)
