# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.np.constants import NPConstants


class FedAdam(ModelAggregator):
    """Apply an adaptive server step to the mean client update (equal-size sites)."""

    def __init__(self):
        super().__init__()
        self.weights = np.array([0.0, 0.0, -0.6])
        self.first = np.zeros_like(self.weights)
        self.second = np.zeros_like(self.weights)
        self.received = []

    def accept_model(self, model):
        self.received.append(model.params[NPConstants.NUMPY_KEY])

    def aggregate_model(self):
        delta = np.mean(self.received, axis=0) - self.weights
        self.first = 0.9 * self.first + 0.1 * delta
        self.second = 0.999 * self.second + 0.001 * delta**2
        self.weights += 0.05 * self.first / (np.sqrt(self.second) + 0.001)
        self.reset_stats()
        return FLModel(params={NPConstants.NUMPY_KEY: self.weights.copy()})

    def reset_stats(self):
        self.received.clear()


def make_aggregator():
    return FedAdam()
