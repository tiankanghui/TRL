# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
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

# /// script
# dependencies = [
#     "trl",
#     "peft",
#     "trackio",
#     "kernels",
# ]
# ///

"""
# Full training:
python examples/scripts/gkd.py \
    --model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17 \
    --teacher_model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --dataset_name /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/chatbot_arena_completions \
    --learning_rate 2e-5 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --output_dir gkd-model \
    --logging_steps 1 \
    --max_new_tokens 1024 \
    --lmbda 1.0 \
    --num_train_epochs 1 

# Local dataset (save once with network, then pass --dataset_name /path/to/data):
# python -c "from datasets import load_dataset; load_dataset('trl-lib/chatbot_arena_completions').save_to_disk('/path/to/data')"

# LoRA:
python examples/scripts/gkd.py \
    --model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --teacher_model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --dataset_name /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/chatbot_arena_completions \
    --learning_rate 2e-4 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --output_dir /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/test-output \
    --num_train_epochs 1 \
    --use_peft \
    --lora_r 64 \
    --lora_target_modules all-linear \
    --lora_alpha 16
"""

import os
from collections import Counter

import torch
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, GenerationConfig

from trl import (
    LogCompletionsCallback,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.experimental.gkd import GKDConfig, GKDTrainer


# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


def _summarize_devices(name: str, module: torch.nn.Module) -> None:
    """Summarize parameter element counts per device."""
    c = Counter()
    for t in module.parameters():
        c[str(t.device)] += t.numel()
    total = sum(c.values()) or 1
    lines = [f"  {dev}: {n / 1e6:.2f}M params ({100 * n / total:.1f}%)" for dev, n in sorted(c.items())]
    print(f"[{name}] {type(module).__name__}")
    print("\n".join(lines) if lines else "  (no parameters)")


def _hf_device_map(module: torch.nn.Module):
    """Resolve hf_device_map from PreTrainedModel or Peft-wrapped modules."""
    m = module
    if hasattr(m, "hf_device_map") and m.hf_device_map is not None:
        return m.hf_device_map
    if hasattr(m, "get_base_model"):
        base = m.get_base_model()
        if hasattr(base, "hf_device_map") and base.hf_device_map is not None:
            return base.hf_device_map
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        inner = m.base_model.model
        if hasattr(inner, "hf_device_map") and inner.hf_device_map is not None:
            return inner.hf_device_map
    return None


def print_gkd_model_placement(trainer: GKDTrainer) -> None:
    print("=== GKD 模型数量与设备分配 ===")
    print("逻辑模型数量: 2 (student + teacher)；PEFT 时 student 为 PeftModel，非第三套完整模型。\n")

    um = trainer.accelerator.unwrap_model(trainer.model)
    ut = trainer.accelerator.unwrap_model(trainer.teacher_model)

    dm_s = _hf_device_map(um)
    dm_t = _hf_device_map(ut)
    if dm_s is not None:
        print("[student] hf_device_map (层 -> 设备，节选前 8 项):")
        items = list(dm_s.items())[:8]
        for k, v in items:
            print(f"  {k!r}: {v}")
        if len(dm_s) > 8:
            print(f"  ... 共 {len(dm_s)} 项")
    else:
        print("[student] 无 hf_device_map（可能整卡或单 device）")

    if dm_t is not None:
        print("[teacher] hf_device_map (节选前 8 项):")
        items = list(dm_t.items())[:8]
        for k, v in items:
            print(f"  {k!r}: {v}")
        if len(dm_t) > 8:
            print(f"  ... 共 {len(dm_t)} 项")
    else:
        print("[teacher] 无 hf_device_map")

    print()
    _summarize_devices("student (unwrapped)", um)
    print()
    _summarize_devices("teacher (unwrapped)", ut)
    print("=== 结束 ===\n")


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, GKDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    ################
    # Model & Tokenizer
    ################
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        dtype=model_args.dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    teacher_model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        dtype=model_args.dtype,
        use_cache=True,
    )
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        teacher_model_kwargs["device_map"] = get_kbit_device_map()
        teacher_model_kwargs["quantization_config"] = quantization_config
    else:
        teacher_model_kwargs.setdefault("device_map", "auto")

    training_args.teacher_model_init_kwargs = teacher_model_kwargs

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset
    ################
    dataset_path = script_args.dataset_name
    if (
        dataset_path
        and os.path.isdir(dataset_path)
        and os.path.isfile(os.path.join(dataset_path, "dataset_dict.json"))
    ):
        dataset = load_from_disk(dataset_path)
    else:
        dataset = load_dataset(dataset_path, name=script_args.dataset_config)

    ################
    # Training
    ################
    trainer = GKDTrainer(
        model=model_args.model_name_or_path,
        teacher_model=training_args.teacher_model_name_or_path,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
    )

    print_gkd_model_placement(trainer)

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_new_tokens, do_sample=True, temperature=training_args.temperature
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
