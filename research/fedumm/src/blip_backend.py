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

"""BLIP-VQA backend: LoRA on text_encoder + text_decoder."""

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import BlipForQuestionAnswering, BlipProcessor

try:
    from .common import vqa_soft_score
    from .model_registry import register_backend
except ImportError:
    from common import vqa_soft_score  # type: ignore[no-redef]
    from model_registry import register_backend  # type: ignore[no-redef]

_DEFAULT_MODEL = "Salesforce/blip-vqa-base"


class BLIPVQADataset(Dataset):
    def __init__(self, hf_ds, processor, max_q_len=64, max_a_len=16):
        self.ds, self.proc = hf_ds, processor
        self.max_q, self.max_a = max_q_len, max_a_len

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        img = ex["image"].convert("RGB")
        enc = self.proc(
            images=img,
            text=ex["question"],
            padding="max_length",
            truncation=True,
            max_length=self.max_q,
            return_tensors="pt",
        )
        lab = self.proc.tokenizer(
            ex["multiple_choice_answer"],
            padding="max_length",
            truncation=True,
            max_length=self.max_a,
            return_tensors="pt",
        )
        decoder_input_ids = lab["input_ids"].squeeze(0).clone()
        labels = decoder_input_ids.clone()
        labels[lab["attention_mask"].squeeze(0) == 0] = -100
        return {
            "pixel_values": enc["pixel_values"].squeeze(0),
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "decoder_input_ids": decoder_input_ids,
            "labels": labels,
            "decoder_attention_mask": lab["attention_mask"].squeeze(0),
            "gt_answers": [a["answer"] for a in ex["answers"]],
        }


class BLIPBackend:
    name = "blip_vqa"

    def build_model_and_processor(self, model_name_or_path, lora_r, lora_alpha, lora_dropout, device):
        model_id = model_name_or_path or _DEFAULT_MODEL
        processor = BlipProcessor.from_pretrained(model_id)
        model = BlipForQuestionAnswering.from_pretrained(model_id)

        cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["query", "key", "value"],
        )
        model.text_encoder = get_peft_model(model.text_encoder, cfg)
        model.text_decoder = get_peft_model(model.text_decoder, cfg)
        for n, p in model.named_parameters():
            p.requires_grad = "lora_" in n

        model.to(device)
        return model, processor

    def build_dataset(self, hf_ds, processor, max_q_len, max_a_len):
        return BLIPVQADataset(hf_ds, processor, max_q_len, max_a_len)

    def collate_fn(self, batch):
        out = {}
        for k in [
            "pixel_values",
            "input_ids",
            "attention_mask",
            "decoder_input_ids",
            "labels",
            "decoder_attention_mask",
        ]:
            out[k] = torch.stack([b[k] for b in batch])
        out["gt_answers"] = [b["gt_answers"] for b in batch]
        return out

    def train_step(self, model, batch, device):
        return model(
            pixel_values=batch["pixel_values"].to(device, non_blocking=True),
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            decoder_input_ids=batch["decoder_input_ids"].to(device, non_blocking=True),
            labels=batch["labels"].to(device, non_blocking=True),
            decoder_attention_mask=batch["decoder_attention_mask"].to(device, non_blocking=True),
        ).loss

    @torch.no_grad()
    def evaluate(self, model, dataloader, processor, device):
        model.eval()
        total_score, total = 0.0, 0
        for batch in dataloader:
            gen = model.generate(
                input_ids=batch["input_ids"].to(device),
                pixel_values=batch["pixel_values"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                max_new_tokens=5,
            )
            preds = processor.tokenizer.batch_decode(gen, skip_special_tokens=True)
            for p, gt in zip(preds, batch["gt_answers"]):
                total_score += vqa_soft_score(p, gt)
                total += 1
        if total == 0:
            raise ValueError("Evaluation dataloader is empty — check eval dataset and --max_eval_samples.")
        return total_score / total

    def hf_dataset_name(self):
        return "HuggingFaceM4/VQAv2"

    def hf_train_split(self):
        return "train"

    def hf_eval_split(self):
        return "validation[:50%]"

    def keep_columns(self):
        return ["image", "question", "multiple_choice_answer", "answers"]


register_backend("blip_vqa", BLIPBackend())


class BLIPLoRAModel(torch.nn.Module):
    """LoRA-wrapped BLIP-VQA model for NVFlare server-side model initialization.

    Delegates to BLIPBackend so the LoRA configuration is defined in one place.
    When ``lora_only=True``, only LoRA weights (and when ``include_lora_a=False``,
    only ``lora_B`` weights) are exposed in ``state_dict()`` to halve communication
    payload under Shared-LoRA-A federation.
    """

    def __init__(
        self,
        model_name_or_path: str = "",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        lora_only: bool = False,
        include_lora_a: bool = True,
    ):
        super().__init__()
        self.lora_only = bool(lora_only)
        self.include_lora_a = bool(include_lora_a)
        model, _ = BLIPBackend().build_model_and_processor(model_name_or_path, lora_r, lora_alpha, lora_dropout, "cpu")
        if self.lora_only:
            self._lora_state = {}
            for name, param in model.named_parameters():
                if "lora_" not in name:
                    continue
                if not self.include_lora_a and "lora_A" in name:
                    continue
                self._lora_state["model." + name] = param.detach().cpu().to(torch.float32).clone()
            self.model = None
        else:
            self._lora_state = None
            self.model = model

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):  # type: ignore[override]
        if self._lora_state is not None:
            out = {} if destination is None else destination
            for k, v in self._lora_state.items():
                out[prefix + k] = v.clone()
            return out
        return super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):  # type: ignore[override]
        if self._lora_state is not None:
            for k, v in state_dict.items():
                tensor = torch.from_numpy(v) if not isinstance(v, torch.Tensor) else v
                self._lora_state[k] = tensor.detach().cpu().to(torch.float32).clone()
            return torch.nn.modules.module._IncompatibleKeys([], [])
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, **kwargs):
        if self.model is None:
            raise NotImplementedError("BLIPLoRAModel(lora_only=True) is a LoRA-only server state container.")
        return self.model(**kwargs)
