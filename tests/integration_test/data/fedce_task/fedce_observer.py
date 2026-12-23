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

import os
import runpy
from functools import partial
from pathlib import Path

import torch


def main():
    import nvflare.client as flare

    receive_model, send_model = flare.receive, flare.send
    folder = Path("fedce_evidence")
    folder.mkdir(exist_ok=True)
    current_round = None
    scores = {}
    minus_params = None
    optimizer_state = None

    def receive(*args, **kwargs):
        nonlocal current_round
        model = receive_model(*args, **kwargs)
        if model is None:
            return None
        current_round = model.current_round
        scores[current_round] = []
        torch.save({"params": model.params, "meta": model.meta}, folder / f"{current_round}_input.pt")
        return model

    def send(model, *args, **kwargs):
        torch.save(
            {
                "params": model.params,
                "metrics": model.metrics,
                "meta": model.meta,
                "pid": os.getpid(),
                "validations": scores[current_round],
                "minus_params": minus_params,
                "optimizer": optimizer_state,
                "torch_rng": torch.get_rng_state(),
            },
            folder / f"{current_round}_output.pt",
        )
        return send_model(model, *args, **kwargs)

    flare.receive, flare.send = receive, send
    namespace = runpy.run_path(str(Path(__file__).with_name("shipped_client.py")), run_name="fedce_shipped")
    validate_model = namespace["_validate"]
    train_model = namespace["_train"]

    def train(*args, **kwargs):
        nonlocal optimizer_state
        train_model(*args, **kwargs)
        optimizer_state = kwargs["optimizer"].state_dict()

    def validate(model, *args, **kwargs):
        nonlocal minus_params
        # Validation Dice can coincide even for different models. Capture the second validation's weights.
        minus_params = None
        if scores[current_round]:
            minus_params = {name: param.detach().cpu() for name, param in model.named_parameters()}
        score = validate_model(model, *args, **kwargs)
        scores[current_round].append(float(score))
        return score

    namespace["main"].__globals__["_validate"] = validate
    namespace["main"].__globals__["_train"] = train
    # Exercise the shipped training loop with a smaller instance of the same UNet.
    namespace["main"].__globals__["UNet"] = partial(namespace["UNet"], init_features=4)
    namespace["main"](namespace["_parse_args"]())


if __name__ == "__main__":
    main()
