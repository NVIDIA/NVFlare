# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Server model factory template for an NVFLARE Hugging Face Trainer job.

The companion ``job.py`` template runs the local FedAvg simulation. The
snapshot helper in ``scripts/resolve_model_snapshot.py`` resolves the artifacts
used by the job. The recipe calls ``server_model.ServerModel`` to construct
its model from the adapted source project's ``load_model`` factory.

Return the checked ``torch.nn.Module`` directly to preserve the
``state_dict`` keys used by the patched Trainer client.
"""

import torch
from model import load_model


class ServerModel:
    """Construct the same importable model used by the patched Trainer."""

    def __new__(cls, model_name_or_path: str, **model_kwargs):
        model = load_model(model_name_or_path=model_name_or_path, **model_kwargs)
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"load_model() must return torch.nn.Module, got {type(model).__name__}")
        return model
