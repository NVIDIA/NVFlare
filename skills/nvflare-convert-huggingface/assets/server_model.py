# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Server model factory template for a converted Hugging Face Trainer job.

The recipe in ``job.py`` uses ``server_model.ServerModel`` to construct its
server-side model. Adapt the import and ``load_model`` call to the source
project's model factory. The class checks that the factory returns a
``torch.nn.Module`` and returns it directly to preserve the ``state_dict``
keys used by the patched Trainer client.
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
