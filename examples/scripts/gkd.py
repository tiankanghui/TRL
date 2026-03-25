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
accelerate launch --multi_gpu --num_processes=8 examples/scripts/gkd.py \
    --model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17 \
    --teacher_model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --dataset_name /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/reasoning-gdk-data \
    --learning_rate 2e-5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --output_dir /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/test-output/gkd-model \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --max_new_tokens 1024 \
    --max_length 4096 \
    --lmbda 1.0 \
    --num_train_epochs 1


python examples/scripts/gkd.py \
    --model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17 \
    --teacher_model_name_or_path /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --dataset_name /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/reasoning-gdk-data \
    --learning_rate 2e-5 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --output_dir /mnt/shared-storage-gpfs2/sfteval/tiankanghui/trl/test-output/gkd-model \
    --logging_steps 1 \
    --max_new_tokens 1024 \
    --max_length 4096 \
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

import copy
import os
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset, load_from_disk
from PIL import Image
from transformers import AutoProcessor, GenerationConfig

from trl import (
    LogCompletionsCallback,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.data_utils import prepare_multimodal_messages
from trl.experimental.gkd import GKDConfig, GKDTrainer


# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


_FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _list_video_frames_from_dir(video_dir: str, sample_idx: int | None = None, field_name: str | None = None, video_idx: int | None = None) -> list[str]:
    path = Path(video_dir)
    if not path.exists():
        raise FileNotFoundError(f"Invalid video path: {video_dir}")
    if not path.is_dir():
        raise TypeError(
            f"Video path must be a frame directory, got non-directory path: {video_dir}."
        )

    frame_paths = sorted(
        str(frame_path)
        for frame_path in path.iterdir()
        if frame_path.is_file() and frame_path.suffix.lower() in _FRAME_SUFFIXES
    )
    if not frame_paths:
        location = f"sample {sample_idx}, field `{field_name}[{video_idx}]`" if sample_idx is not None else video_dir
        raise ValueError(f"No frame images found at {location}: {video_dir}")
    return frame_paths


@dataclass
class CustomScriptArguments(ScriptArguments):
    r"""
    Arguments for the script.

    Args:
        video_fps (`float`, *optional*, defaults to `2.0`):
            Sampling fps used for video inputs.
    """

    video_fps: float = field(default=2.0, metadata={"help": "Sampling fps used for video inputs."})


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


@dataclass
class DataCollatorForVisionLanguageGKD:
    """
    Data collator for multimodal GKD prompt-completion datasets.

    Expected dataset format per example:
    - `prompt` (`list[dict]`):
      ChatML messages before the assistant target.
    - `completion` (`list[dict]`):
      ChatML assistant target messages.
    - `images` (`list`):
      A list of image objects (e.g. PIL.Image.Image).
    - `image` (*optional*):
      A single image. If present, it is converted to `images=[image]`.
    - `videos` (`list[dict]`, *optional*):
      A list of video dictionaries. Each item should contain a `path` key.
    - `video` (*optional*):
      A single video path or dictionary. If present, it is converted to `videos=[video]`.

    The collator returns:
    - `input_ids`, `attention_mask`, `labels` for student/teacher forward
    - `prompts`, `prompt_attention_mask` for on-policy generation
    - vision tensors returned by processor (e.g. `pixel_values`, `image_grid_thw`)
    """

    processor: Any
    max_length: int | None = None
    ignore_index: int = -100
    video_fps: float = 2.0

    def _to_pil_image(self, image_like: Any, sample_idx: int, field_name: str, image_idx: int) -> Image.Image:
        if isinstance(image_like, Image.Image):
            return image_like.convert("RGB")
        if isinstance(image_like, str):
            path = Path(image_like)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Invalid image path at sample {sample_idx}, field `{field_name}[{image_idx}]`: {image_like}"
                )
            with Image.open(path) as img:
                return img.convert("RGB")
        if isinstance(image_like, dict):
            image_bytes = image_like.get("bytes")
            image_path = image_like.get("path")
            if image_bytes is not None:
                with Image.open(BytesIO(image_bytes)) as img:
                    return img.convert("RGB")
            if image_path is not None:
                path = Path(image_path)
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Invalid image path at sample {sample_idx}, field `{field_name}[{image_idx}]`: {image_path}"
                    )
                with Image.open(path) as img:
                    return img.convert("RGB")

        raise TypeError(
            f"Unsupported image type at sample {sample_idx}, field `{field_name}[{image_idx}]`: "
            f"{type(image_like).__name__}. Expected path string, PIL image, or datasets image dict."
        )

    def _get_images(self, example: dict[str, Any]) -> list[Any]:
        if "images" in example:
            raw_images = example["images"]
            if raw_images is None:
                return []
            if not isinstance(raw_images, list):
                raise TypeError(
                    f"Field `images` must be a list, got {type(raw_images).__name__}."
                )
            return raw_images
        if "image" in example:
            return [] if example["image"] is None else [example["image"]]
        return []

    def _get_videos(self, example: dict[str, Any]) -> list[Any]:
        if "videos" in example:
            raw_videos = example["videos"]
            if raw_videos is None:
                return []
            if not isinstance(raw_videos, list):
                raise TypeError(f"Field `videos` must be a list, got {type(raw_videos).__name__}.")
            return raw_videos
        if "video" in example:
            return [] if example["video"] is None else [example["video"]]
        return []

    def _resolve_video_path(self, video_like: Any, sample_idx: int, field_name: str, video_idx: int) -> str:
        if isinstance(video_like, str):
            video_path = video_like
        elif isinstance(video_like, dict):
            video_path = video_like.get("path")
            if video_path is None:
                raise KeyError(
                    f"Missing `path` in video dict at sample {sample_idx}, field `{field_name}[{video_idx}]`."
                )
        else:
            raise TypeError(
                f"Unsupported video type at sample {sample_idx}, field `{field_name}[{video_idx}]`: "
                f"{type(video_like).__name__}. Expected path string or dict with `path`."
            )

        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Invalid video path at sample {sample_idx}, field `{field_name}[{video_idx}]`: {video_path}"
            )
        return str(path)

    def _prepare_video_messages(self, messages: list[dict[str, Any]], video_paths: list[str]) -> list[dict[str, Any]]:
        if not video_paths:
            return copy.deepcopy(messages)

        prepared = copy.deepcopy(messages)
        video_entries = [{"type": "video", "video": video_path, "fps": self.video_fps} for video_path in video_paths]

        first_user_idx = next((idx for idx, msg in enumerate(prepared) if msg.get("role") == "user"), None)
        if first_user_idx is None:
            raise ValueError("Video sample must contain at least one user message.")

        user_message = prepared[first_user_idx]
        user_content = user_message.get("content")
        if isinstance(user_content, str):
            user_message["content"] = [*video_entries, {"type": "text", "text": user_content}]
        elif isinstance(user_content, list):
            user_message["content"] = [*video_entries, *user_content]
        else:
            raise TypeError(
                f"Unsupported user content type for video sample: {type(user_content).__name__}. "
                "Expected string or list."
            )

        return prepared

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        prompts_text = []
        full_text = []
        images_batch = []
        videos_batch = []
        videos_metadata_batch = []

        for sample_idx, example in enumerate(examples):
            if "prompt" not in example or "completion" not in example:
                raise KeyError("Each example must contain `prompt` and `completion` for multimodal GKD training.")
            raw_images = self._get_images(example)
            raw_videos = self._get_videos(example)
            if raw_images and raw_videos:
                raise ValueError("A sample cannot contain both image(s) and video(s) in this training script.")
            field_name = "images" if "images" in example else "image"
            example_images = [
                self._to_pil_image(image_like, sample_idx=sample_idx, field_name=field_name, image_idx=i)
                for i, image_like in enumerate(raw_images)
            ]
            if raw_videos:
                video_field_name = "videos" if "videos" in example else "video"
                example_video_paths = [
                    self._resolve_video_path(video_like, sample_idx, video_field_name, i)
                    for i, video_like in enumerate(raw_videos)
                ]
                example_videos = [
                    _list_video_frames_from_dir(video_path, sample_idx, video_field_name, i)
                    for i, video_path in enumerate(example_video_paths)
                ]
                example_videos_metadata = [
                    {
                        "total_num_frames": len(video_frames),
                        "fps": self.video_fps,
                        "frames_indices": list(range(len(video_frames))),
                    }
                    for video_frames in example_videos
                ]
                prompt_messages = self._prepare_video_messages(example["prompt"], video_paths=example_video_paths)
                completion_messages = self._prepare_video_messages(example["completion"], video_paths=[])
            else:
                example_videos = []
                example_videos_metadata = []
                prompt_messages = prepare_multimodal_messages(example["prompt"], images=example_images)
                completion_messages = prepare_multimodal_messages(example["completion"], images=[])
            prompts_text.append(
                self.processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            )
            full_text.append(self.processor.apply_chat_template(prompt_messages + completion_messages, tokenize=False))
            images_batch.append(example_images)
            videos_batch.append(example_videos)
            videos_metadata_batch.append(example_videos_metadata)

        processor_kwargs = {
            "text": prompts_text,
            "padding": True,
            "padding_side": "left",
            "return_tensors": "pt",
            "add_special_tokens": False,
        }
        if self.max_length is not None:
            processor_kwargs["truncation"] = True
            processor_kwargs["max_length"] = self.max_length
        has_images = not all(img_list == [] for img_list in images_batch)
        has_videos = not all(video_list == [] for video_list in videos_batch)
        if has_images and has_videos:
            raise ValueError("A batch cannot mix image and video samples in this training script.")
        if has_images:
            processor_kwargs["images"] = images_batch
        elif has_videos:
            processor_kwargs["videos"] = videos_batch
            processor_kwargs["video_metadata"] = videos_metadata_batch
            processor_kwargs["do_sample_frames"] = False
        prompt_batch = self.processor(**processor_kwargs)

        processor_kwargs["text"] = full_text
        full_batch = self.processor(**processor_kwargs)

        input_ids = full_batch["input_ids"]
        attention_mask = full_batch["attention_mask"]
        prompt_attention_mask = prompt_batch["attention_mask"]
        prompt_input_ids = prompt_batch["input_ids"]
        labels = input_ids.clone()
        labels[attention_mask == 0] = self.ignore_index

        prompt_lengths = prompt_attention_mask.sum(dim=1)
        full_lengths = attention_mask.sum(dim=1)
        for i in range(input_ids.size(0)):
            completion_start = int((input_ids.size(1) - full_lengths[i] + prompt_lengths[i]).item())
            labels[i, :completion_start] = self.ignore_index

        output = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompts": prompt_input_ids,
            "prompt_attention_mask": prompt_attention_mask,
        }
        for key in (
            "pixel_values",
            "pixel_attention_mask",
            "image_sizes",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
        ):
            if key in full_batch:
                output[key] = full_batch[key]

        return output


def _prepare_video_messages_for_filter(messages: list[dict[str, Any]], video_paths: list[str], video_fps: float):
    if not video_paths:
        return copy.deepcopy(messages)

    prepared = copy.deepcopy(messages)
    video_entries = [{"type": "video", "video": video_path, "fps": video_fps} for video_path in video_paths]
    first_user_idx = next((idx for idx, msg in enumerate(prepared) if msg.get("role") == "user"), None)
    if first_user_idx is None:
        raise ValueError("Video sample must contain at least one user message.")

    user_message = prepared[first_user_idx]
    user_content = user_message.get("content")
    if isinstance(user_content, str):
        user_message["content"] = [*video_entries, {"type": "text", "text": user_content}]
    elif isinstance(user_content, list):
        user_message["content"] = [*video_entries, *user_content]
    else:
        raise TypeError(
            f"Unsupported user content type for video sample: {type(user_content).__name__}. Expected string or list."
        )
    return prepared


def filter_by_length_exact(example, processor, max_length, video_fps: float = 2.0):
    """精确计算长度，会加载图片，速度较慢"""
    try:
        from trl.data_utils import prepare_multimodal_messages
        from PIL import Image
        from pathlib import Path

        # 加载图片（简化版，按需扩展）
        raw_images = example.get("images") or ([example["image"]] if example.get("image") else [])
        images = []
        for img_like in (raw_images if isinstance(raw_images, list) else [raw_images]):
            if img_like is None:
                continue
            if isinstance(img_like, Image.Image):
                images.append(img_like.convert("RGB"))
            elif isinstance(img_like, str) and Path(img_like).is_file():
                images.append(Image.open(img_like).convert("RGB"))
            # 其他类型按需扩展...
        
        # 加载视频路径
        raw_videos = example.get("videos") or ([example["video"]] if example.get("video") else [])
        video_paths = []
        videos = []
        for video_like in (raw_videos if isinstance(raw_videos, list) else [raw_videos]):
            if video_like is None:
                continue
            if isinstance(video_like, str):
                video_path = video_like
            elif isinstance(video_like, dict):
                video_path = video_like.get("path")
            else:
                continue
            if video_path is not None and Path(video_path).exists():
                video_paths.append(str(video_path))
                videos.append(_list_video_frames_from_dir(str(video_path)))

        if images and videos:
            return False

        # 准备 messages（按图像或视频分支）
        if videos:
            prompt_messages = _prepare_video_messages_for_filter(example["prompt"], video_paths, video_fps)
            completion_messages = _prepare_video_messages_for_filter(example["completion"], [], video_fps)
        else:
            prompt_messages = prepare_multimodal_messages(example["prompt"], images=images)
            completion_messages = prepare_multimodal_messages(example["completion"], images=[])
        full_messages = prompt_messages + completion_messages
        
        # 应用 template + tokenize（processor 会自动处理图片占位）
        text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
        
        # 关键：传入图片和文本一起 tokenize，得到真实长度
        if videos:
            video_metadata = [
                {
                    "total_num_frames": len(video_frames),
                    "fps": video_fps,
                    "frames_indices": list(range(len(video_frames))),
                }
                for video_frames in videos
            ]
            encoded = processor(
                text=text,
                videos=[videos],
                video_metadata=[video_metadata],
                do_sample_frames=False,
                truncation=False,
                add_special_tokens=False,
            )
        else:
            encoded = processor(text=text, images=images if images else None, truncation=False, add_special_tokens=False)
        
        return len(encoded["input_ids"]) <= max_length
    except Exception as e:
        # 把真实报错打印出来，如果是 NoneType 或者是路径不对，你一眼就能看出来
        print(f"\n[Filter Error] 样本处理失败，原因: {e}")
        return False

if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, GKDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    import os
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device_map = {"": local_rank} 

    ################
    # Model & Processor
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
        # model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["device_map"] = device_map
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
        # teacher_model_kwargs["device_map"] = get_kbit_device_map()
        teacher_model_kwargs["device_map"] = device_map
        teacher_model_kwargs["quantization_config"] = quantization_config
    else:
        teacher_model_kwargs.setdefault("device_map", "auto")

    training_args.teacher_model_init_kwargs = teacher_model_kwargs

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        max_pixels= int(1024 * 4.5 * 32 * 32),
        min_pixels=int(64  * 32 * 32),
        video_max_pixles = int(1024 * 4.5 * 32 * 32),
        video_min_pixles = int(64  * 32 * 32),
        video_total_pixles = int(1024 * 1 * 32 * 32),
        min_frames = int(4),
        max_frames = int(12),
        pad_to_multiple_of = 2,
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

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

    # ============ 新增：按长度过滤 ============
    if training_args.max_length is not None:
        print(f"🔍 开始过滤长度 > {training_args.max_length} 的样本...")

        filter_func = lambda x: filter_by_length_exact(x, processor, training_args.max_length, script_args.video_fps)

        # 记录过滤前样本数
        train_before = len(dataset[script_args.dataset_train_split]) if script_args.dataset_train_split in dataset else 0
        eval_before = len(dataset[script_args.dataset_test_split]) if script_args.dataset_test_split in dataset else 0

        # 应用过滤（按 split 分别处理）
        if script_args.dataset_train_split in dataset:
            dataset[script_args.dataset_train_split] = dataset[script_args.dataset_train_split].filter(
                filter_func, num_proc=8, desc="Filtering train set"
            )
        if script_args.dataset_test_split in dataset:
            dataset[script_args.dataset_test_split] = dataset[script_args.dataset_test_split].filter(
                filter_func, num_proc=8, desc="Filtering eval set"
            )

        # 记录过滤后样本数
        train_after = len(dataset[script_args.dataset_train_split]) if script_args.dataset_train_split in dataset else 0
        eval_after = len(dataset[script_args.dataset_test_split]) if script_args.dataset_test_split in dataset else 0

        # 统计过滤数量
        train_filtered = train_before - train_after
        eval_filtered = eval_before - eval_after
        total_before = train_before + eval_before
        total_after = train_after + eval_after
        total_filtered = total_before - total_after

        print("✅ 过滤完成")
        if train_before > 0:
            print(
                f"[train] 过滤前: {train_before}, 过滤后: {train_after}, "
                f"过滤数: {train_filtered}, 保留率: {train_after / train_before:.2%}"
            )
        if eval_before > 0:
            print(
                f"[eval ] 过滤前: {eval_before}, 过滤后: {eval_after}, "
                f"过滤数: {eval_filtered}, 保留率: {eval_after / eval_before:.2%}"
            )
        if total_before > 0:
            print(
                f"[total] 过滤前: {total_before}, 过滤后: {total_after}, "
                f"过滤数: {total_filtered}, 保留率: {total_after / total_before:.2%}"
            )
    # =========================================

    ################
    # Training
    ################
    # trainer = GKDTrainer(
    #     model=model_args.model_name_or_path,
    #     teacher_model=training_args.teacher_model_name_or_path,
    #     args=training_args,
    #     train_dataset=dataset[script_args.dataset_train_split],
    #     eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
    #     processing_class=tokenizer,
    #     peft_config=get_peft_config(model_args),
    # )

    from student_qwen_3_5 import StudentQwen3_5ForConditionalGeneration
    # from transformers.models.qwen3_5.modeling_qwen3_5 import StudentQwen3_5ForConditionalGeneration

    student_kwargs = dict(training_args.model_init_kwargs or {})

    # 如果你没开量化（quantization_config is None），要保证多卡加载行为和原 create_model_from_path 一致
    # if "quantization_config" not in student_kwargs:
    #     student_kwargs.setdefault("device_map", "auto")

    student_use_cache = student_kwargs.pop("use_cache", None)
    student_model = StudentQwen3_5ForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        **student_kwargs,
    )
    if student_use_cache is not None:
        student_model.config.use_cache = student_use_cache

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

    vlm_collator = DataCollatorForVisionLanguageGKD(
        processor=processor, max_length=training_args.max_length, video_fps=script_args.video_fps
    )

    trainer = GKDTrainer(
        model=student_model,  # 这里传对象
        teacher_model=training_args.teacher_model_name_or_path,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        data_collator=vlm_collator,
        processing_class=processor,
        peft_config=get_peft_config(model_args),
    )

    print_gkd_model_placement(trainer)

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_new_tokens, do_sample=True, temperature=training_args.temperature
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
