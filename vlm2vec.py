"""Qwen2-VL-2B embedding inference with the published VLM2Vec DoRA adapter."""

import json
from pathlib import Path


ADAPTER = ("TIGER-Lab/VLM2Vec-Qwen2VL-2B", "7717deedf0631e6f520b7c83c8f82dcbc2c4c21e")
BASE = ("Qwen/Qwen2-VL-2B-Instruct", "895c3a49bc3fa70a340399125c650a463535e71c")
IMAGE_TOKEN = "<|image_pad|>"
IMAGE_PROMPT = f"{IMAGE_TOKEN} Represent the given image."


class Vlm2VecEncoder:
    def __init__(self, adapter_dir, base_dir, device, threads):
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from transformers import Qwen2VLForConditionalGeneration, Qwen2VLImageProcessor
        from transformers import Qwen2TokenizerFast

        self.device = device
        self.torch = torch
        torch.set_num_threads(threads)
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        if adapter_dir is None:
            adapter_dir = Path(snapshot_download(
                ADAPTER[0], revision=ADAPTER[1],
                allow_patterns=["adapter_config.json", "adapter_model.bin", "preprocessor_config.json",
                                "tokenizer.json", "tokenizer_config.json"],
            ))
        base = str(base_dir.resolve()) if base_dir else BASE[0]
        options = {"local_files_only": True} if base_dir else {"revision": BASE[1]}

        image_config = json.loads((adapter_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.image_processor = Qwen2VLImageProcessor.from_pretrained(
            adapter_dir, local_files_only=True,
            size={"shortest_edge": image_config["min_pixels"], "longest_edge": image_config["max_pixels"]},
        )
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(adapter_dir, local_files_only=True)
        self.tokenizer.padding_side = "right"

        model, info = Qwen2VLForConditionalGeneration.from_pretrained(
            base, output_loading_info=True, use_safetensors=True, **options,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"The Qwen checkpoint did not load all encoder weights: {info}")
        adapter = get_peft_model(model, PeftConfig.from_pretrained(adapter_dir))
        weights = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
        # Transformers moved the decoder layers into its language_model submodule.
        weights = {
            key.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.", 1): value
            for key, value in weights.items()
        }
        expected = get_peft_model_state_dict(adapter)
        if weights.keys() != expected.keys() or any(weights[key].shape != value.shape for key, value in expected.items()):
            raise ValueError("The DoRA adapter weights do not match the Qwen2-VL decoder")
        report = set_peft_model_state_dict(adapter, weights)
        if report.unexpected_keys or any(".lora_" in key for key in report.missing_keys):
            raise ValueError(f"Some DoRA weights were not applied: {report}")
        self.model = adapter.merge_and_unload(safe_merge=True).model.to(device).eval()

    def encode(self, texts, images=None):
        vision = {}
        if images is not None:
            vision = self.image_processor(images=images, return_tensors="pt")
            merge_area = self.image_processor.merge_size**2
            texts = [
                text.replace(IMAGE_TOKEN, IMAGE_TOKEN * (int(grid.prod()) // merge_area), 1)
                for text, grid in zip(texts, vision["image_grid_thw"], strict=True)
            ]
        text_tokens = self.tokenizer(texts, padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in {**text_tokens, **vision}.items()}
        torch = self.torch
        with torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False).last_hidden_state
            last = inputs["attention_mask"].sum(dim=1) - 1
            pooled = hidden[torch.arange(len(texts), device=self.device), last]
            return torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()

    def question(self, text):
        return self.encode([text])

    def images(self, files, batch_size):
        import numpy as np
        from PIL import Image

        batches = []
        for start in range(0, len(files), batch_size):
            if start and (start // batch_size) % 16 == 0:
                print(f"Encoded {start}/{len(files)} VLM2Vec gallery images", flush=True)
            photos = []
            for path in files[start:start + batch_size]:
                with Image.open(path) as image:
                    photos.append(image.convert("RGB"))
            batches.append(self.encode([IMAGE_PROMPT] * len(photos), photos))
        return np.concatenate(batches)
