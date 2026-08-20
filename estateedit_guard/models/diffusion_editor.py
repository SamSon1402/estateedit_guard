from pathlib import Path
from typing import Any
import torch
from PIL import Image
from estateedit_guard.config import ModelConfig


class DiffusionInpaintEditor:
    """Lazy Diffusers wrapper with a LoRA hook and explicit generation controls."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self._pipe: Any | None = None
        self._active_lora: str | None = None

    @property
    def model_id(self) -> str:
        return self.config.inpaint_model_id

    def _load(self):
        if self._pipe is not None:
            return self._pipe

        from diffusers import AutoPipelineForInpainting

        kwargs = {"torch_dtype": self.config.dtype}
        if self.config.dtype == torch.float16:
            kwargs["variant"] = "fp16"

        pipe = AutoPipelineForInpainting.from_pretrained(
            self.config.inpaint_model_id, **kwargs
        )

        if self.config.enable_cpu_offload and torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.config.device)

        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        self._pipe = pipe
        return pipe

    def load_lora(self, lora_path: str | Path, adapter_name: str = "real_estate") -> None:
        pipe = self._load()
        pipe.load_lora_weights(str(lora_path), adapter_name=adapter_name)
        if hasattr(pipe, "set_adapters"):
            pipe.set_adapters([adapter_name], adapter_weights=[1.0])
        self._active_lora = str(lora_path)

    def generate(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str,
        *,
        negative_prompt: str = (
            "changed windows, changed doors, warped walls, distorted floor, "
            "changed room geometry, duplicate furniture, artifacts"
        ),
        steps: int = 28,
        guidance_scale: float = 6.0,
        seed: int = 42,
    ) -> Image.Image:
        pipe = self._load()
        generator = torch.Generator(device=self.config.device).manual_seed(seed)
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        return result.images[0].convert("RGB")
