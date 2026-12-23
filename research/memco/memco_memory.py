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

"""Pool distinct episode votes and select relations using a one-sided Wilson bound."""

from statistics import NormalDist


def lower_bound(support, contradict):
    total = support + contradict
    if not total:
        return 0.0
    quantile = NormalDist().inv_cdf(0.95)
    rate = support / total
    center = rate + quantile**2 / (2 * total)
    margin = quantile * ((rate * (1 - rate) + quantile**2 / (4 * total)) / total) ** 0.5
    return max(0.0, (center - margin) / (1 + quantile**2 / total))


def record(ledger, relation, episode, supported):
    """A mixed episode contributes one contradicting vote, not multiple trials."""
    votes = ledger.setdefault(relation, {})
    votes[episode] = votes.get(episode, True) and supported


def aggregate(ledgers):
    """Rebuild a snapshot from local ledgers, never re-counting incoming snapshots."""
    pooled = {}
    for ledger in ledgers:
        for key, votes in ledger.items():
            combined = pooled.setdefault(key, {})
            for episode, supports in votes.items():
                combined[episode] = combined.get(episode, True) and supports

    decisions = {}
    for key, votes in sorted(pooled.items()):
        support = sum(votes.values())
        contradict = len(votes) - support
        bound = lower_bound(support, contradict)
        decisions[key] = dict(support=support, contradict=contradict, bound=bound, accepted=bound >= 0.35)
    return decisions
