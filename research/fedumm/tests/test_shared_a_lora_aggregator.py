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

"""Unit tests for research/fedumm/src/shared_a_lora_aggregator.py."""

import os
import sys
import unittest

import numpy as np

_FEDUMM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _FEDUMM_DIR not in sys.path:
    sys.path.insert(0, _FEDUMM_DIR)

from src.shared_a_lora_aggregator import (  # noqa: E402
    AppConstants,
    AppEventType,
    FLMetaKey,
    FLModel,
    ModelLearnableKey,
    ParamsType,
    SharedALoRAFedAvgAggregator,
    compute_payload_bytes,
    freeze_lora_a_parameters,
    init_orthonormal_random_lora_a,
    init_pretrained_svd_lora_a,
)

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


class TestSharedALoRAFedAvgAggregator(unittest.TestCase):
    def test_1_exact_algebraic_shared_a_merge_and_zero_cross_terms(self):
        """With identical shared lora_A, weighted LoRA delta equals (sum w_k B_k) @ A exactly."""
        rng = np.random.default_rng(42)
        d_out, d_in, rank, k_clients = 32, 24, 4, 6
        a_shared = rng.standard_normal((rank, d_in)).astype(np.float32)
        weights = np.array([10.0, 20.0, 15.0, 5.0, 30.0, 20.0], dtype=np.float64)
        weights_norm = weights / weights.sum()

        agg = SharedALoRAFedAvgAggregator(
            shared_lora_a=True,
            scale_mode="none",
            outer_lr=1.0,
            outer_lr_schedule="constant",
            outer_momentum=0.0,
            use_swa=False,
        )

        exact_delta_w = np.zeros((d_out, d_in), dtype=np.float32)
        for idx in range(k_clients):
            b_k = rng.standard_normal((d_out, rank)).astype(np.float32)
            exact_delta_w += float(weights_norm[idx]) * (b_k @ a_shared)
            agg.accept_model(
                FLModel(
                    params={"layer.lora_B.default.weight": b_k},
                    meta={"client_name": f"site-{idx + 1}", FLMetaKey.NUM_STEPS_CURRENT_ROUND: float(weights[idx])},
                )
            )

        out = agg.aggregate_model()
        agg.reset_stats()
        self.assertIn("layer.lora_B.default.weight", out.params)
        self.assertNotIn("layer.lora_A.default.weight", out.params)
        merged_delta_w = out.params["layer.lora_B.default.weight"] @ a_shared
        self.assertLess(float(np.max(np.abs(merged_delta_w - exact_delta_w))), 1e-5)
        self.assertEqual(agg.history[-1]["shared_lora_a_max_drift"], 0.0)

    def test_2_exact_50_percent_communication_reduction(self):
        """Square (d x d) LoRA-B-only exchange cuts both upload and download bytes by exactly 50.0%."""
        d, rank = 768, 16
        full_params = {}
        shared_params = {}
        for i in range(12):
            a_mat = np.ones((rank, d), dtype=np.float32)
            b_mat = np.ones((d, rank), dtype=np.float32)
            full_params[f"model.layer.{i}.lora_A.default.weight"] = a_mat
            full_params[f"model.layer.{i}.lora_B.default.weight"] = b_mat
            shared_params[f"model.layer.{i}.lora_B.default.weight"] = b_mat

        full_bytes = compute_payload_bytes(full_params)["total_bytes"]
        shared_bytes = compute_payload_bytes(shared_params)["total_bytes"]
        self.assertEqual(shared_bytes * 2, full_bytes)

        agg = SharedALoRAFedAvgAggregator(shared_lora_a=True, scale_mode="none", outer_momentum=0.0)
        for idx in range(4):
            agg.accept_model(
                FLModel(
                    params=shared_params,
                    meta={"client_name": f"site-{idx + 1}", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10},
                )
            )
        out = agg.aggregate_model()
        stats = agg.history[-1]
        self.assertEqual(stats["per_client_upload_bytes"], shared_bytes)
        self.assertEqual(stats["per_client_download_bytes"], shared_bytes)
        self.assertEqual(compute_payload_bytes(out.params)["lora_a_bytes"], 0)

    def test_3_alignment_aware_sqrt_k_scaling_and_cosine_outer_lr(self):
        """Agreed client deltas stay at 1.0x; orthogonal client deltas scale up; cosine LR anneals smoothly."""
        # Case A: identical client deltas -> eta == 1.0
        agg_same = SharedALoRAFedAvgAggregator(
            shared_lora_a=True,
            scale_mode="sqrt_k",
            scale_power=0.75,
            scale_cap=2.5,
            outer_lr=1.0,
            outer_lr_schedule="constant",
            outer_momentum=0.0,
        )
        base = np.array([[1.0, -2.0], [0.5, 1.5]], dtype=np.float32)
        for _ in range(4):
            agg_same.accept_model(
                FLModel(params={"m.lora_B": base.copy()}, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1})
            )
        out_same = agg_same.aggregate_model()
        self.assertAlmostEqual(agg_same.history[-1]["mean_alignment_scale"], 1.0, places=5)
        self.assertLess(float(np.max(np.abs(out_same.params["m.lora_B"] - base))), 1e-5)

        # Case B: 4 mutually orthogonal unit deltas -> norm_ratio == 2.0, eta = 2.0**0.5 = sqrt(2)
        agg_orth = SharedALoRAFedAvgAggregator(
            shared_lora_a=True,
            scale_mode="sqrt_k",
            scale_power=0.5,
            scale_cap=2.5,
            outer_lr=1.15,
            outer_lr_schedule="cosine",
            outer_lr_min=0.45,
            outer_momentum=0.0,
            total_rounds=5,
        )
        for r in range(5):
            for i in range(4):
                v = np.zeros((4,), dtype=np.float32)
                v[i] = 1.0
                prev = agg_orth._global_params.get("m.lora_B", np.zeros((4,), dtype=np.float32))
                agg_orth.accept_model(
                    FLModel(params={"m.lora_B": prev + v}, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1})
                )
            agg_orth.aggregate_model()
            agg_orth.reset_stats()

        self.assertAlmostEqual(agg_orth.history[0]["mean_alignment_scale"], np.sqrt(2.0), places=4)
        self.assertAlmostEqual(agg_orth.history[0]["outer_lr_eff"], 1.15, places=5)
        self.assertAlmostEqual(agg_orth.history[-1]["outer_lr_eff"], 0.45, places=5)

    def test_4_outer_momentum_and_final_round_swa(self):
        """Polyak outer momentum accumulates velocity and SWA emits averaged weights on final round."""
        agg = SharedALoRAFedAvgAggregator(
            shared_lora_a=True,
            scale_mode="none",
            outer_lr=1.0,
            outer_lr_schedule="constant",
            outer_momentum=0.6,
            nesterov=False,
            use_swa=True,
            swa_start_round=1,
            emit_swa_on_final_round=True,
            total_rounds=3,
        )
        for r in range(3):
            prev = agg._global_params.get("k.lora_B", np.zeros((2, 2), dtype=np.float32))
            for i in range(2):
                agg.accept_model(
                    FLModel(
                        params={"k.lora_B": prev + np.ones((2, 2), dtype=np.float32)},
                        meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                    )
                )
            out = agg.aggregate_model()
            agg.reset_stats()
            if r < 2:
                self.assertFalse(agg.history[-1]["emitted_swa"])
            else:
                self.assertTrue(agg.history[-1]["emitted_swa"])
                # R0: g=1 (v=1); R1: v=1.6, g=2.6; R2: v=1.96, g=4.56; SWA(R1,R2) = (2.6+4.56)/2 = 3.58
                self.assertAlmostEqual(float(out.params["k.lora_B"][0, 0]), 3.58, places=4)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_5_deterministic_orthonormal_and_svd_shared_lora_a_init(self):
        """Two independent clients produce bit-identical orthonormal lora_A and frozen requires_grad=False."""

        class _DummyLoRALayer(nn.Module):
            def __init__(self, d_out=32, d_in=64, rank=8, seed=0):
                super().__init__()
                gen = torch.Generator().manual_seed(seed)
                self.base_layer = nn.Linear(d_in, d_out, bias=False)
                self.base_layer.weight.data.copy_(torch.randn((d_out, d_in), generator=gen))
                self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, rank, bias=False)})
                self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, d_out, bias=False)})

        m1 = _DummyLoRALayer(seed=7)
        m2 = _DummyLoRALayer(seed=7)
        init_orthonormal_random_lora_a(m1, seed=42, basis_scale=1.0)
        init_orthonormal_random_lora_a(m2, seed=42, basis_scale=1.0)
        freeze_lora_a_parameters(m1, freeze=True)

        a1 = m1.lora_A["default"].weight.detach()
        a2 = m2.lora_A["default"].weight.detach()
        self.assertEqual(float(torch.max(torch.abs(a1 - a2)).item()), 0.0)
        gram = a1 @ a1.T
        self.assertLess(float(torch.max(torch.abs(gram - torch.eye(8))).item()), 1e-5)
        self.assertEqual(float(torch.max(torch.abs(m1.lora_B["default"].weight)).item()), 0.0)
        self.assertFalse(m1.lora_A["default"].weight.requires_grad)
        self.assertTrue(m1.lora_B["default"].weight.requires_grad)

        m3 = _DummyLoRALayer(seed=7)
        m4 = _DummyLoRALayer(seed=7)
        init_pretrained_svd_lora_a(m3, basis_scale=1.0, device="cpu")
        init_pretrained_svd_lora_a(m4, basis_scale=1.0, device="cpu")
        self.assertEqual(
            float(torch.max(torch.abs(m3.lora_A["default"].weight - m4.lora_A["default"].weight)).item()),
            0.0,
        )

    def test_6_default_config_cosine_and_alignment_scaling(self):
        """Default SharedALoRAFedAvgAggregator settings anneal outer LR from 1.15 to 0.45 with p=0.75."""
        agg = SharedALoRAFedAvgAggregator(total_rounds=10)
        self.assertEqual(agg.scale_mode, "sqrt_k")
        self.assertAlmostEqual(agg.scale_power, 0.75, places=6)
        self.assertAlmostEqual(agg.outer_lr, 1.15, places=6)
        self.assertEqual(agg.outer_lr_schedule, "cosine")
        self.assertAlmostEqual(agg.outer_lr_min, 0.45, places=6)
        self.assertAlmostEqual(agg.outer_momentum, 0.6, places=6)
        for _ in range(10):
            for i in range(4):
                v = np.zeros((4,), dtype=np.float32)
                v[i] = 1.0
                prev = agg._global_params.get("m.lora_B", np.zeros((4,), dtype=np.float32))
                agg.accept_model(
                    FLModel(params={"m.lora_B": prev + v}, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1})
                )
            agg.aggregate_model()
            agg.reset_stats()
        self.assertAlmostEqual(agg.history[0]["outer_lr_eff"], 1.15, places=5)
        self.assertAlmostEqual(agg.history[-1]["outer_lr_eff"], 0.45, places=5)
        self.assertAlmostEqual(agg.history[0]["mean_alignment_scale"], 2.0**0.75, places=4)

    def test_restored_nonzero_initial_weights(self):
        """Restored nonzero initial_ckpt weights stay unchanged with zero client training."""

        class _DummyFLContext:
            def __init__(self, props):
                self._props = dict(props)

            def get_prop(self, key, default=None):
                return self._props.get(key, default)

        b0 = np.array([[0.5, -1.25], [2.0, 0.75]], dtype=np.float32)

        # Path A: seeded via NVFlare INITIAL_MODEL_LOADED / AppConstants.GLOBAL_MODEL
        agg = SharedALoRAFedAvgAggregator(outer_lr=1.15, outer_lr_schedule="constant", outer_momentum=0.0)
        fl_ctx = _DummyFLContext({AppConstants.GLOBAL_MODEL: {ModelLearnableKey.WEIGHTS: {"m.lora_B": b0.copy()}}})
        agg.handle_event(AppEventType.INITIAL_MODEL_LOADED, fl_ctx)

        for idx in range(2):
            agg.accept_model(
                FLModel(
                    params={"m.lora_B": b0.copy()},
                    params_type=ParamsType.FULL,
                    meta={"client_name": f"site-{idx + 1}", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                )
            )
        out_r0 = agg.aggregate_model()
        agg.reset_stats()
        self.assertLess(float(np.max(np.abs(out_r0.params["m.lora_B"] - b0))), 1e-6)

        # Round 1 with an actual client delta updates relative to b0 cleanly
        delta = np.array([[0.1, -0.2], [0.05, 0.3]], dtype=np.float32)
        for idx in range(2):
            agg.accept_model(
                FLModel(
                    params={"m.lora_B": (b0 + delta).copy()},
                    params_type=ParamsType.FULL,
                    meta={"client_name": f"site-{idx + 1}", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                )
            )
        out_r1 = agg.aggregate_model()
        agg.reset_stats()
        expected_r1 = b0 + 1.15 * delta
        self.assertLess(float(np.max(np.abs(out_r1.params["m.lora_B"] - expected_r1))), 1e-5)

        # Path B: seeded directly via initial_params constructor hook
        agg_direct = SharedALoRAFedAvgAggregator(
            outer_lr=1.15,
            outer_lr_schedule="constant",
            outer_momentum=0.6,
            initial_params={"m.lora_B": b0.copy()},
        )
        agg_direct.accept_model(
            FLModel(
                params={"m.lora_B": b0.copy()},
                params_type=ParamsType.FULL,
                meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
            )
        )
        out_direct = agg_direct.aggregate_model()
        self.assertLess(float(np.max(np.abs(out_direct.params["m.lora_B"] - b0))), 1e-6)

    def test_diff_transfer_type(self):
        """ParamsType.DIFF matches ParamsType.FULL across multiple rounds, momentum, and final SWA."""
        b0 = np.array([[0.25, -0.5], [0.75, 1.0]], dtype=np.float32)
        round_client_deltas = [
            [
                np.array([[1.0, 0.0], [0.0, 0.5]], dtype=np.float32),
                np.array([[0.0, 1.0], [-0.5, 0.0]], dtype=np.float32),
            ],
            [
                np.array([[0.4, -0.2], [0.3, 0.1]], dtype=np.float32),
                np.array([[0.2, 0.6], [-0.1, 0.5]], dtype=np.float32),
            ],
            [
                np.array([[-0.3, 0.2], [0.5, -0.4]], dtype=np.float32),
                np.array([[0.1, 0.4], [0.2, 0.2]], dtype=np.float32),
            ],
        ]

        common_kwargs = dict(
            shared_lora_a=True,
            scale_mode="sqrt_k",
            scale_power=0.75,
            outer_lr=1.15,
            outer_lr_schedule="cosine",
            outer_lr_min=0.45,
            outer_momentum=0.6,
            use_swa=True,
            swa_start_round=1,
            emit_swa_on_final_round=True,
            total_rounds=3,
            initial_params={"m.lora_B": b0.copy()},
        )
        agg_full = SharedALoRAFedAvgAggregator(**common_kwargs)
        agg_diff = SharedALoRAFedAvgAggregator(**common_kwargs)

        server_full = b0.copy()
        server_diff = b0.copy()

        for r_idx, client_deltas in enumerate(round_client_deltas):
            for c_idx, d_k in enumerate(client_deltas):
                meta = {"client_name": f"site-{c_idx + 1}", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10}
                agg_full.accept_model(
                    FLModel(params={"m.lora_B": (server_full + d_k).copy()}, params_type=ParamsType.FULL, meta=meta)
                )
                agg_diff.accept_model(
                    FLModel(params={"m.lora_B": d_k.copy()}, params_type=ParamsType.DIFF, meta=meta)
                )

            out_full = agg_full.aggregate_model()
            agg_full.reset_stats()
            out_diff = agg_diff.aggregate_model()
            agg_diff.reset_stats()

            self.assertEqual(out_full.params_type, ParamsType.FULL)
            self.assertEqual(out_diff.params_type, ParamsType.DIFF)

            # Mirror NVFlare FLModelUtils.update_model semantics
            server_full = out_full.params["m.lora_B"].copy()
            server_diff = (server_diff + out_diff.params["m.lora_B"]).astype(np.float32)

            self.assertLess(
                float(np.max(np.abs(server_diff - server_full))),
                1e-5,
                msg=f"DIFF diverged from FULL at round {r_idx}",
            )
        self.assertTrue(agg_diff.history[-1]["emitted_swa"])


if __name__ == "__main__":
    unittest.main()
