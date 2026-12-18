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

"""Drop-in Shared-LoRA-A FedAvg ModelAggregator and helpers for NVFlare FedUMM.

Upgrades ``FedAvgRecipe`` in ``research/fedumm/job.py`` with a single-argument drop-in
(``aggregator=SharedALoRAFedAvgAggregator(...)``):

1. Exact Shared-LoRA-A Aggregation and 50% Communication Reduction:
   All K clients freeze ``lora_A`` to an identical deterministic orthonormal basis ``A``
   and exchange only ``lora_B``. Because ``A`` is shared across every client:
       sum_k w_k * (s * B_k @ A) == s * (sum_k w_k * B_k) @ A
   This eliminates all K * (K - 1) LoRA FedAvg cross-terms (B_i @ A_j) while halving
   per-round LoRA upload and download bytes.

2. Alignment-Aware ``sqrt(K)`` Delta Scaling:
   Under strong non-IID skew (e.g., K=16, Dirichlet alpha=0.1), client deltas become
   nearly orthogonal so plain weighted averaging shrinks effective update norms by
   ``~1/sqrt(K)``. Measuring per-tensor alignment ``mean_norm / norm(mean_delta)`` keeps
   agreed layers near ``1.0x`` while recovering update magnitude on heterogeneous layers
   up to ``min(sqrt(K_eff), scale_cap)``.

3. Server-Side Damped Outer Momentum, Cosine Outer LR, and Optional SWA:
   Applies server-side Polyak (or Nesterov) outer momentum to aggregated LoRA deltas with
   optional cosine outer-LR decay and merge-endpoint weight averaging (SWA) at zero extra
   inference cost.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    from nvflare.apis.fl_constant import FLMetaKey
    from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
    from nvflare.app_common.abstract.model import ModelLearnableKey
    from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
    from nvflare.app_common.app_constant import AppConstants
    from nvflare.app_common.app_event_type import AppEventType
    from nvflare.app_common.utils.fl_model_utils import FLModelUtils
except ImportError:  # pragma: no cover - enables standalone unit tests without nvflare installed

    class FLMetaKey:  # type: ignore[no-redef]
        NUM_STEPS_CURRENT_ROUND = "NUM_STEPS_CURRENT_ROUND"

    class AppConstants:  # type: ignore[no-redef]
        GLOBAL_MODEL = "__global_model__"
        TRAIN_SHAREABLE = "__train_shareable__"

    class AppEventType:  # type: ignore[no-redef]
        INITIAL_MODEL_LOADED = "_initial_model_loaded"
        BEFORE_TRAIN_TASK = "_before_train_task"

    class ModelLearnableKey:  # type: ignore[no-redef]
        WEIGHTS = "weights"
        META = "meta"

    class ParamsType:  # type: ignore[no-redef]
        FULL = "FULL"
        DIFF = "DIFF"

    class FLModel:  # type: ignore[no-redef]
        def __init__(
            self,
            params=None,
            params_type="FULL",
            metrics=None,
            current_round=None,
            meta=None,
            **kwargs,
        ):
            self.params = params
            self.params_type = params_type
            self.metrics = metrics
            self.current_round = current_round
            self.meta = meta or {}

    class ModelAggregator:  # type: ignore[no-redef]
        def __init__(self):
            self.fl_ctx = None

        def handle_event(self, event_type: str, fl_ctx: Any):
            pass

        def info(self, message: str):
            pass

        def warning(self, message: str):
            pass

    FLModelUtils = None  # type: ignore[assignment]


_LOGGER = logging.getLogger(__name__)


def _to_numpy_fp32(val: Any) -> np.ndarray:
    if torch is not None and isinstance(val, torch.Tensor):
        return val.detach().cpu().to(torch.float32).numpy()
    return np.asarray(val, dtype=np.float32)


def _from_numpy_like(arr: np.ndarray, template: Any) -> Any:
    if torch is not None and isinstance(template, torch.Tensor):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=template.dtype)
    dtype = getattr(template, "dtype", np.float32)
    return np.asarray(arr, dtype=dtype)


def compute_payload_bytes(params: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Compute exact serialized tensor byte counts split by lora_A, lora_B, and other keys."""
    total_bytes = 0
    lora_a_bytes = 0
    lora_b_bytes = 0
    other_bytes = 0
    num_tensors = 0
    for key, val in (params or {}).items():
        if torch is not None and isinstance(val, torch.Tensor):
            nbytes = int(val.numel() * val.element_size())
        else:
            arr = np.asarray(val)
            nbytes = int(arr.nbytes)
        total_bytes += nbytes
        num_tensors += 1
        if "lora_A" in key:
            lora_a_bytes += nbytes
        elif "lora_B" in key:
            lora_b_bytes += nbytes
        else:
            other_bytes += nbytes
    return {
        "total_bytes": total_bytes,
        "lora_a_bytes": lora_a_bytes,
        "lora_b_bytes": lora_b_bytes,
        "other_bytes": other_bytes,
        "num_tensors": num_tensors,
    }


def freeze_lora_a_parameters(model: Any, *, freeze: bool = True) -> Dict[str, int]:
    """Freeze (or unfreeze) all ``lora_A`` parameters while keeping ``lora_B`` trainable.

    In ``research/fedumm/client.py``, ``get_trainable_params(model)`` filters by
    ``if p.requires_grad``, so freezing ``lora_A`` automatically halves per-round LoRA
    upload bytes without changing the client training loop.
    """
    n_lora_a = 0
    n_lora_b = 0
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad = not freeze
            n_lora_a += param.numel()
        elif "lora_B" in name:
            param.requires_grad = True
            n_lora_b += param.numel()
    return {"lora_a_params": n_lora_a, "lora_b_params": n_lora_b}


def init_orthonormal_random_lora_a(
    model: Any,
    *,
    seed: int = 42,
    basis_scale: float = 1.0,
) -> int:
    """Initialize each PEFT LoRA layer's ``lora_A`` to a deterministic isotropic orthonormal basis.

    Uses per-layer seeded CPU Gaussian matrices followed by reduced QR decomposition with
    sign canonicalization so every FL client produces the exact same well-conditioned
    ``lora_A`` basis (``A @ A.T == basis_scale**2 * I_r``) with 0.0 cross-client drift and
    zero extra communication. ``lora_B`` is zeroed so initial ``Delta_W == 0`` bit-for-bit.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for init_orthonormal_random_lora_a.")
    initialized = 0
    with torch.no_grad():
        for layer_idx, (_name, module) in enumerate(model.named_modules()):
            lora_a_dict = getattr(module, "lora_A", None)
            lora_b_dict = getattr(module, "lora_B", None)
            if lora_a_dict is None or lora_b_dict is None or "default" not in lora_a_dict:
                continue
            lora_a = lora_a_dict["default"].weight
            lora_b = lora_b_dict["default"].weight
            r, d_in = int(lora_a.shape[0]), int(lora_a.shape[1])

            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) * 100003 + layer_idx * 97 + r * 13 + d_in)
            mat = torch.randn((d_in, r), generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(mat, mode="reduced")  # (d_in, r), Q^T Q = I_r
            qt = q.T.contiguous()
            for row_idx in range(r):
                max_idx = int(torch.argmax(torch.abs(qt[row_idx])).item())
                if qt[row_idx, max_idx].item() < 0.0:
                    qt[row_idx].neg_()

            lora_a.copy_((qt * float(basis_scale)).to(device=lora_a.device, dtype=lora_a.dtype))
            lora_b.zero_()
            initialized += 1
    return initialized


def init_pretrained_svd_lora_a(
    model: Any,
    *,
    basis_scale: float = 1.0,
    device: Optional[str] = None,
    cache_path: Optional[str] = None,
) -> int:
    """Initialize each PEFT LoRA layer's ``lora_A`` from top-r right singular vectors of ``W_0``.

    Signs of each singular vector are canonicalized (max-abs entry positive) so every FL
    client obtains the exact same ``lora_A`` basis with 0.0 drift. ``lora_B`` is zeroed.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for init_pretrained_svd_lora_a.")

    cached_basis: Optional[Dict[str, Any]] = None
    if cache_path and os.path.exists(cache_path):
        cached_basis = torch.load(cache_path, map_location="cpu", weights_only=False)

    svd_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    computed_basis: Dict[str, Any] = {}
    initialized = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            base_layer = getattr(module, "base_layer", None)
            lora_a_dict = getattr(module, "lora_A", None)
            lora_b_dict = getattr(module, "lora_B", None)
            if base_layer is None or lora_a_dict is None or lora_b_dict is None:
                continue
            if not hasattr(base_layer, "weight") or "default" not in lora_a_dict:
                continue

            lora_a = lora_a_dict["default"].weight
            lora_b = lora_b_dict["default"].weight
            r, d_in = int(lora_a.shape[0]), int(lora_a.shape[1])

            if (
                cached_basis is not None
                and name in cached_basis
                and cached_basis[name].shape == (r, d_in)
            ):
                vh_r = cached_basis[name].to(dtype=torch.float32)
            else:
                w = base_layer.weight.detach().to(device=svd_device, dtype=torch.float32)
                if w.ndim != 2:
                    continue
                _, _, vh = torch.linalg.svd(w, full_matrices=False)
                vh_r = vh[:r, :].to(device="cpu", dtype=torch.float32).clone()
                for row_idx in range(r):
                    max_idx = int(torch.argmax(torch.abs(vh_r[row_idx])).item())
                    if vh_r[row_idx, max_idx].item() < 0.0:
                        vh_r[row_idx].neg_()
                if cache_path:
                    computed_basis[name] = vh_r.clone()

            lora_a.copy_((vh_r * float(basis_scale)).to(device=lora_a.device, dtype=lora_a.dtype))
            lora_b.zero_()
            initialized += 1

    if cache_path and computed_basis:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp_path = f"{cache_path}.{os.getpid()}.tmp"
        torch.save(computed_basis, tmp_path)
        os.replace(tmp_path, cache_path)

    return initialized


def setup_shared_lora_a(
    model: Any,
    *,
    init_mode: str = "ortho_random",
    seed: int = 42,
    basis_scale: float = 1.0,
    device: Optional[str] = None,
    cache_path: Optional[str] = None,
) -> Dict[str, int]:
    """Initialize a deterministic shared ``lora_A`` basis and freeze ``lora_A`` across clients."""
    if init_mode == "ortho_random":
        init_orthonormal_random_lora_a(model, seed=seed, basis_scale=basis_scale)
    elif init_mode == "pretrained_svd":
        init_pretrained_svd_lora_a(model, basis_scale=basis_scale, device=device, cache_path=cache_path)
    elif init_mode == "kaiming":
        pass
    else:
        raise ValueError(
            f"Unsupported shared_lora_a init_mode={init_mode!r}; "
            "expected 'ortho_random', 'pretrained_svd', or 'kaiming'"
        )
    return freeze_lora_a_parameters(model, freeze=True)


class SharedALoRAFedAvgAggregator(ModelAggregator):
    """Drop-in NVFlare ModelAggregator implementing exact Shared-LoRA-A FedAvg for FedUMM.

    Compatible with ``nvflare.app_opt.pt.recipes.fedavg.FedAvgRecipe`` in both
    NumPy (default) and PyTorch exchange formats.
    """

    def __init__(
        self,
        shared_lora_a: bool = True,
        scale_mode: str = "sqrt_k",
        scale_power: float = 0.75,
        scale_cap: float = 2.5,
        min_scale: float = 1.0,
        outer_lr: float = 1.15,
        outer_lr_schedule: str = "cosine",
        outer_lr_min: float = 0.45,
        outer_momentum: float = 0.6,
        nesterov: bool = False,
        client_weighting: str = "num_steps",
        use_swa: bool = False,
        swa_start_round: int = 7,
        emit_swa_on_final_round: bool = True,
        total_rounds: Optional[int] = None,
        eps: float = 1e-8,
        initial_params: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        if scale_mode not in ("none", "sqrt_k", "fixed"):
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected 'none', 'sqrt_k', or 'fixed'")
        if client_weighting not in ("num_steps", "equal", "sqrt_steps"):
            raise ValueError(
                f"Unsupported client_weighting={client_weighting!r}; expected 'num_steps', 'equal', or 'sqrt_steps'"
            )
        if outer_lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"Unsupported outer_lr_schedule={outer_lr_schedule!r}; expected 'constant' or 'cosine'"
            )

        self.shared_lora_a = bool(shared_lora_a)
        self.scale_mode = scale_mode
        self.scale_power = float(scale_power)
        self.scale_cap = float(scale_cap)
        self.min_scale = float(min_scale)
        self.outer_lr = float(outer_lr)
        self.outer_lr_schedule = outer_lr_schedule
        self.outer_lr_min = float(outer_lr_min)
        self.outer_momentum = float(outer_momentum)
        self.nesterov = bool(nesterov)
        self.client_weighting = client_weighting
        self.use_swa = bool(use_swa)
        self.swa_start_round = int(swa_start_round)
        self.emit_swa_on_final_round = bool(emit_swa_on_final_round)
        self.total_rounds = int(total_rounds) if total_rounds is not None else None
        self.eps = float(eps)

        self._round_idx: int = 0
        self._global_params: Dict[str, np.ndarray] = {}
        self._velocity: Dict[str, np.ndarray] = {}
        self._swa_params: Dict[str, np.ndarray] = {}
        self._swa_count: int = 0
        self.history: List[Dict[str, Any]] = []

        self._contributions: List[Tuple[str, float, Dict[str, Any], Optional[Dict[str, Any]], int]] = []
        self._templates: Dict[str, Any] = {}
        self._params_type: Any = ParamsType.FULL

        if initial_params:
            self.seed_global_params(initial_params)

    def seed_global_params(self, params: Optional[Dict[str, Any]], *, overwrite: bool = False) -> None:
        """Seed internal global parameter baseline (e.g., when resuming from ``initial_ckpt``)."""
        if not params:
            return
        for k, v in params.items():
            if not overwrite and k in self._global_params:
                continue
            if torch is not None and isinstance(v, torch.Tensor):
                self._global_params[k] = _to_numpy_fp32(v).copy()
            elif isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                self._global_params[k] = v.astype(np.float32, copy=True)

    @staticmethod
    def _extract_params_dict(obj: Any) -> Optional[Dict[str, Any]]:
        if obj is None:
            return None
        if isinstance(obj, FLModel):
            if isinstance(obj.params, dict) and obj.params_type in (None, ParamsType.FULL):
                return obj.params
            return None
        if isinstance(obj, dict):
            weights = obj.get(ModelLearnableKey.WEIGHTS)
            if isinstance(weights, dict):
                return weights
            if type(obj) is dict:
                return obj
        return None

    def _maybe_seed_global_params_from_fl_ctx(self, fl_ctx: Any) -> None:
        if fl_ctx is None or not hasattr(fl_ctx, "get_prop"):
            return
        global_model = fl_ctx.get_prop(AppConstants.GLOBAL_MODEL)
        params = self._extract_params_dict(global_model)
        if params:
            self.seed_global_params(params, overwrite=False)

    def handle_event(self, event_type: str, fl_ctx: Any):
        super().handle_event(event_type, fl_ctx)
        if event_type == AppEventType.INITIAL_MODEL_LOADED:
            self._maybe_seed_global_params_from_fl_ctx(fl_ctx)
        elif event_type == AppEventType.BEFORE_TRAIN_TASK and self._round_idx == 0 and not self._global_params:
            if fl_ctx is None or not hasattr(fl_ctx, "get_prop"):
                return
            shareable = fl_ctx.get_prop(AppConstants.TRAIN_SHAREABLE)
            if shareable is None:
                return
            params = None
            if not isinstance(shareable, FLModel) and FLModelUtils is not None:
                try:
                    fl_model = FLModelUtils.from_shareable(shareable, fl_ctx)
                except Exception:
                    fl_model = None
                params = self._extract_params_dict(fl_model)
            if params is None:
                params = self._extract_params_dict(shareable)
            if params:
                self.seed_global_params(params, overwrite=False)

    def _safe_info(self, message: str) -> None:
        if getattr(self, "fl_ctx", None) is not None:
            self.info(message)
        else:
            _LOGGER.info(message)

    def reset_stats(self):
        self._contributions = []
        self._templates = {}

    def _extract_weight(self, model: FLModel) -> float:
        meta = model.meta or {}
        raw_steps = meta.get(FLMetaKey.NUM_STEPS_CURRENT_ROUND, meta.get("n_train", 1.0))
        try:
            steps = float(raw_steps)
        except (TypeError, ValueError):
            steps = 1.0
        if not math.isfinite(steps) or steps <= 0.0:
            steps = 1.0
        if self.client_weighting == "equal":
            return 1.0
        if self.client_weighting == "sqrt_steps":
            return math.sqrt(steps)
        return steps

    def accept_model(self, model: FLModel):
        if not model or not model.params:
            return False
        meta = model.meta or {}
        client_name = str(meta.get("client_name", f"client_{len(self._contributions) + 1}"))
        weight = self._extract_weight(model)
        if model.params_type is not None:
            self._params_type = model.params_type
        if not self._templates:
            self._templates = {k: v for k, v in model.params.items()}
        payload_info = compute_payload_bytes(model.params)
        self._contributions.append(
            (
                client_name,
                weight,
                dict(model.params),
                dict(model.metrics) if model.metrics else None,
                payload_info["total_bytes"],
            )
        )
        return True

    def _aggregate_metrics(self, weights: List[float]) -> Optional[Dict[str, float]]:
        sums: Dict[str, float] = {}
        w_sums: Dict[str, float] = {}
        for (_, _, _, metrics, _), w in zip(self._contributions, weights):
            if not metrics:
                continue
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    sums[k] = sums.get(k, 0.0) + w * float(v)
                    w_sums[k] = w_sums.get(k, 0.0) + w
        if not sums:
            return None
        return {k: sums[k] / max(w_sums[k], self.eps) for k in sums}

    def _compute_alignment_and_scale(
        self,
        deltas: List[np.ndarray],
        weights: List[float],
        delta_bar: np.ndarray,
        k_eff: float,
    ) -> Tuple[float, float]:
        """Compute O(K) mean pairwise cosine alignment and bounded sqrt(K) alignment scale."""
        mean_norm = 0.0
        unit_sum = None
        valid_units = 0

        for d, w in zip(deltas, weights):
            n = float(np.linalg.norm(d))
            mean_norm += w * n
            if n > self.eps:
                u = d / n
                unit_sum = u if unit_sum is None else (unit_sum + u)
                valid_units += 1

        if valid_units >= 2 and unit_sum is not None:
            sum_norm_sq = float(np.dot(unit_sum.ravel(), unit_sum.ravel()))
            mean_cos = (sum_norm_sq - float(valid_units)) / float(valid_units * (valid_units - 1))
            mean_cos = max(-1.0, min(1.0, mean_cos))
        else:
            mean_cos = 1.0

        bar_norm = float(np.linalg.norm(delta_bar))
        if self.scale_mode == "none" or bar_norm <= self.eps or mean_norm <= self.eps:
            eta = 1.0
        elif self.scale_mode == "fixed":
            eta = min(self.scale_cap, max(self.min_scale, math.sqrt(max(1.0, k_eff)) ** self.scale_power))
        else:
            norm_ratio = mean_norm / (bar_norm + self.eps)
            raw_eta = norm_ratio ** self.scale_power
            max_allowed = min(self.scale_cap, math.sqrt(max(1.0, k_eff)))
            eta = min(max_allowed, max(self.min_scale, raw_eta))

        return mean_cos, float(eta)

    def aggregate_model(self) -> FLModel:
        if not self._contributions:
            raise RuntimeError("SharedALoRAFedAvgAggregator.aggregate_model called with 0 accepted contributions.")

        r_idx = self._round_idx
        if r_idx == 0:
            self._maybe_seed_global_params_from_fl_ctx(getattr(self, "fl_ctx", None))

        is_diff = self._params_type == ParamsType.DIFF
        raw_weights = [c[1] for c in self._contributions]
        w_total = sum(raw_weights)
        weights = [w / max(w_total, self.eps) for w in raw_weights]
        k_count = len(self._contributions)
        k_eff = 1.0 / max(sum(w * w for w in weights), self.eps)

        upload_bytes_per_client = [c[4] for c in self._contributions]
        all_keys = sorted(self._contributions[0][2].keys())
        lora_a_keys = [k for k in all_keys if "lora_A" in k]
        shared_a_max_drift = 0.0

        if self.shared_lora_a and lora_a_keys:
            for k in lora_a_keys:
                ref = _to_numpy_fp32(self._contributions[0][2][k])
                for _, _, params, _, _ in self._contributions[1:]:
                    drift = float(np.max(np.abs(_to_numpy_fp32(params[k]) - ref)))
                    if drift > shared_a_max_drift:
                        shared_a_max_drift = drift

        target_keys = [k for k in all_keys if "lora_A" not in k] if self.shared_lora_a else all_keys

        if self.outer_lr_schedule == "cosine" and self.total_rounds is not None and self.total_rounds > 1:
            progress = min(1.0, max(0.0, float(r_idx) / float(self.total_rounds - 1)))
            outer_lr_eff = self.outer_lr_min + 0.5 * (self.outer_lr - self.outer_lr_min) * (
                1.0 + math.cos(math.pi * progress)
            )
        else:
            outer_lr_eff = self.outer_lr

        prev_np: Dict[str, np.ndarray] = {}
        step_np: Dict[str, np.ndarray] = {}
        aggr_np: Dict[str, np.ndarray] = {}
        cos_all: List[float] = []
        eta_all: List[float] = []

        for k in target_keys:
            client_arrs = [_to_numpy_fp32(params[k]) for _, _, params, _, _ in self._contributions]
            if k not in self._global_params:
                self._global_params[k] = np.zeros_like(client_arrs[0], dtype=np.float32)

            g_prev = self._global_params[k]
            prev_np[k] = g_prev
            if is_diff:
                deltas = [arr.astype(np.float32) for arr in client_arrs]
            else:
                deltas = [(arr - g_prev).astype(np.float32) for arr in client_arrs]
            delta_bar = np.zeros_like(g_prev, dtype=np.float32)
            for d, w in zip(deltas, weights):
                delta_bar += w * d

            mean_cos, eta = self._compute_alignment_and_scale(deltas, weights, delta_bar, k_eff)
            cos_all.append(mean_cos)
            eta_all.append(eta)

            scaled_delta = (eta * delta_bar).astype(np.float32)
            if self.outer_momentum > 0.0:
                v_prev = self._velocity.get(k)
                v_new = (
                    scaled_delta.copy()
                    if v_prev is None
                    else (self.outer_momentum * v_prev + scaled_delta).astype(np.float32)
                )
                self._velocity[k] = v_new
                if self.nesterov:
                    step = (outer_lr_eff * (scaled_delta + self.outer_momentum * v_new)).astype(np.float32)
                else:
                    step = (outer_lr_eff * v_new).astype(np.float32)
            else:
                step = (outer_lr_eff * scaled_delta).astype(np.float32)

            g_next = (g_prev + step).astype(np.float32)
            self._global_params[k] = g_next
            aggr_np[k] = g_next
            step_np[k] = step

        if self.use_swa and r_idx >= self.swa_start_round:
            n_prev = self._swa_count
            for k in target_keys:
                g_cur = self._global_params[k]
                if k not in self._swa_params:
                    self._swa_params[k] = g_cur.copy()
                else:
                    self._swa_params[k] = ((self._swa_params[k] * n_prev + g_cur) / float(n_prev + 1)).astype(
                        np.float32
                    )
            self._swa_count += 1

        is_final_round = self.total_rounds is not None and (r_idx + 1) >= self.total_rounds
        emitted_swa = bool(self.use_swa and self.emit_swa_on_final_round and is_final_round and self._swa_count > 0)
        if is_diff:
            if emitted_swa:
                emit_np = {
                    k: (self._swa_params[k] - prev_np[k]).astype(np.float32) for k in aggr_np if k in self._swa_params
                }
            else:
                emit_np = step_np
        else:
            emit_np = {k: self._swa_params[k] for k in aggr_np if k in self._swa_params} if emitted_swa else aggr_np

        out_params: Dict[str, Any] = {}
        for k, arr in emit_np.items():
            tpl = self._templates.get(k)
            out_params[k] = _from_numpy_like(arr, tpl) if tpl is not None else arr

        download_info = compute_payload_bytes(out_params)
        download_bytes_per_client = int(download_info["total_bytes"])
        round_rec: Dict[str, Any] = {
            "round": r_idx,
            "num_clients": k_count,
            "k_eff": round(k_eff, 4),
            "emitted_swa": emitted_swa,
            "shared_lora_a_max_drift": shared_a_max_drift,
            "per_client_upload_bytes": int(round(float(np.mean(upload_bytes_per_client)))),
            "per_client_download_bytes": download_bytes_per_client,
            "mean_pairwise_cosine": round(float(np.mean(cos_all)), 6) if cos_all else 1.0,
            "mean_alignment_scale": round(float(np.mean(eta_all)), 6) if eta_all else 1.0,
            "outer_lr_eff": round(float(outer_lr_eff), 6),
        }
        self.history.append(round_rec)

        self._safe_info(
            f"[SharedALoRAFedAvgAggregator] round={r_idx} K={k_count} "
            f"cos={round_rec['mean_pairwise_cosine']:.3f} eta={round_rec['mean_alignment_scale']:.3f} "
            f"up={round_rec['per_client_upload_bytes']}B down={download_bytes_per_client}B swa={emitted_swa}"
        )

        self._round_idx += 1
        aggr_metrics = self._aggregate_metrics(weights)
        return FLModel(
            params=out_params,
            params_type=self._params_type,
            metrics=aggr_metrics,
            current_round=r_idx,
            meta={"round_stats": round_rec},
        )
