from typing import Any
import numpy as np
import torch
from PIL import Image
from estateedit_guard.config import ModelConfig


class MonocularDepthEstimator:
    """Lazy HF depth model used only for verification, not generation."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self._processor: Any | None = None
        self._model: Any | None = None

    def _load(self):
        if self._model is not None:
            return self._processor, self._model

        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self._processor = AutoImageProcessor.from_pretrained(self.config.depth_model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(
            self.config.depth_model_id, torch_dtype=self.config.dtype
        ).to(self.config.device)
        self._model.eval()
        return self._processor, self._model

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> np.ndarray:
        processor, model = self._load()
        batch = processor(images=image, return_tensors="pt")
        batch = {k: v.to(self.config.device) for k, v in batch.items()}
        depth = model(**batch).predicted_depth
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        arr = depth.float().cpu().numpy()
        arr -= arr.min()
        return arr / (arr.max() + 1e-8)
