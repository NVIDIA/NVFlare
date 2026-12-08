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
"""
Shared MedGemma inference helpers for the NVFlare example.

Adapted from the Google Health MedGemma Hugging Face fine-tuning notebook:
https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb
"""

from __future__ import annotations

import os

import torch
from data_utils import DEFAULT_MODEL_NAME_OR_PATH, PROMPT, TISSUE_CLASSES, parse_prediction_label
from model import (
    apply_adapter_state,
    create_peft_medgemma_model,
    infer_modules_to_save_from_state_dict,
    infer_uniform_lora_rank_from_state_dict,
    load_medgemma_base_model,
)
from peft import PeftModel
from transformers import AutoProcessor

NVFLARE_PT_MODEL_KEY = "model"


def load_nvflare_global_pt(pt_path: str) -> dict:
    data = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict from {pt_path}, got {type(data)}")
    state_dict = data.get(NVFLARE_PT_MODEL_KEY)
    if state_dict is None:
        raise ValueError(f"No key {NVFLARE_PT_MODEL_KEY!r} in {pt_path}. Keys: {list(data.keys())}")
    return state_dict


def get_inference_device_map(device: str):
    if not device.startswith("cuda"):
        return None
    if device == "cuda":
        return {"": 0}
    if device.startswith("cuda:"):
        try:
            return {"": int(device.split(":", 1)[1])}
        except ValueError as e:
            raise ValueError(f"Invalid CUDA device string: {device!r}") from e
    raise ValueError(f"Unsupported device string: {device!r}. Use values like 'cuda', 'cuda:1', or 'cpu'.")


def load_model_and_processor(
    model_path: str,
    base_model: str = DEFAULT_MODEL_NAME_OR_PATH,
    device: str = "cuda",
):
    quantized = device.startswith("cuda")
    device_map = get_inference_device_map(device)
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True, use_fast=False)
    processor.tokenizer.padding_side = "left"

    if os.path.isfile(model_path) and model_path.endswith(".pt"):
        print(f"Loading NVFlare global adapter weights from: {model_path}")
        adapter_state = load_nvflare_global_pt(model_path)
        lora_rank = infer_uniform_lora_rank_from_state_dict(adapter_state)
        modules_to_save = infer_modules_to_save_from_state_dict(adapter_state)
        print(f"Inferred global LoRA rank from checkpoint: {lora_rank}")
        if modules_to_save:
            print(f"Inferred modules_to_save from checkpoint: {', '.join(modules_to_save)}")
        model = create_peft_medgemma_model(
            base_model,
            quantized=quantized,
            device_map=device_map,
            lora_rank=lora_rank,
            modules_to_save=modules_to_save,
        )
        apply_adapter_state(model, adapter_state)
    elif os.path.isdir(model_path) and os.path.isfile(os.path.join(model_path, "adapter_config.json")):
        print(f"Loading base model + adapter directory from: {model_path}")
        base = load_medgemma_base_model(base_model, quantized=quantized, device_map=device_map)
        model = PeftModel.from_pretrained(base, model_path, is_trainable=False)
    else:
        print(f"Loading model directly from: {model_path}")
        model = load_medgemma_base_model(
            model_name_or_path=model_path,
            quantized=quantized,
            device_map=device_map,
        )
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        processor.tokenizer.padding_side = "left"

    model.eval()
    model.config.use_cache = True
    model.generation_config.do_sample = False
    model.generation_config.use_cache = True
    model.generation_config.pad_token_id = processor.tokenizer.eos_token_id
    return model, processor


def get_model_device(model) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    return next(model.parameters()).device


def generate_response_texts(model, processor, images: list, max_new_tokens: int) -> list[str]:
    texts = []
    batch_images = []
    for image in images:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        texts.append(processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False).strip())
        batch_images.append([image])

    inputs = processor(text=texts, images=batch_images, return_tensors="pt", padding=True)
    inputs = inputs.to(get_model_device(model))
    prompt_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = output_ids[:, prompt_length:]
    return [text.strip() for text in processor.batch_decode(generated_ids, skip_special_tokens=True)]


def generate_response_text(model, processor, image, max_new_tokens: int) -> str:
    return generate_response_texts(model, processor, [image], max_new_tokens)[0]


def predict_labels(model, processor, images: list, max_new_tokens: int) -> list[tuple[str, int, str]]:
    responses = generate_response_texts(model, processor, images, max_new_tokens)
    results = []
    for response_text in responses:
        predicted_index = parse_prediction_label(response_text)
        predicted_label = TISSUE_CLASSES[predicted_index] if predicted_index >= 0 else "<unparsed>"
        results.append((response_text, predicted_index, predicted_label))
    return results


def predict_label(model, processor, image, max_new_tokens: int) -> tuple[str, int, str]:
    return predict_labels(model, processor, [image], max_new_tokens)[0]
