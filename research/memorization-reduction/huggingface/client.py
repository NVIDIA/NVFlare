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

"""Persistent client training; reference scoring is identical for the fixed comparison."""

import argparse
import inspect
import json
from pathlib import Path

from dossier_data import SEED, SITES
from hf_model import CausalLM, configure, measurement, reference_for, sha256, tokenizer_for, write_json
from training import TrainingSession

import nvflare.client as flare
from nvflare.app_opt.pt.reference_scorer import FrozenReferenceScorer
from nvflare.app_opt.pt.trap_loss import PTTRAPLoss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True)
    parser.add_argument("--measurements", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trap-weight", type=float, choices=(0.0, 0.5, 1.0, 2.0, 4.0), default=4.0)
    args = parser.parse_args()
    configure()
    flare.init()
    site = flare.get_site_name()
    rows = json.loads((Path(args.assets) / "cohorts.json").read_text())[site]["train"]
    module = CausalLM(args.assets).to(args.device)
    reference = reference_for(args.assets, args.device)
    session = TrainingSession(
        module,
        rows,
        tokenizer_for(args.assets),
        args.device,
        SEED + SITES.index(site),
        weight=args.trap_weight,
        reference=reference,
    )
    write_json(
        Path(args.measurements) / f"{site}-imports.json",
        {
            cls.__name__: {"path": inspect.getfile(cls), "sha256": sha256(inspect.getfile(cls))}
            for cls in (FrozenReferenceScorer, PTTRAPLoss)
        },
    )
    while flare.is_running():
        incoming = flare.receive()
        if incoming is None:
            break
        resources = {}
        with measurement(resources, args.device):
            module.load_state_dict(incoming.params, strict=True)
            steps = session.epoch()
            state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
        resources.update(
            trap_weight=args.trap_weight,
            seed=SEED,
            steps=steps,
            cumulative_steps=session.steps,
            reference_seconds=session.reference_seconds,
            reference_fingerprint=reference.reference_fingerprint,
        )
        write_json(Path(args.measurements) / f"{site}-round-{incoming.current_round}.json", resources)
        flare.send(
            flare.FLModel(params=state, current_round=incoming.current_round, meta={"NUM_STEPS_CURRENT_ROUND": steps})
        )


if __name__ == "__main__":
    main()
