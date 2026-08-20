from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ModelConfig:
    inpaint_model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    enable_cpu_offload: bool = False


@dataclass(frozen=True)
class GuardThresholds:
    max_outside_mask_mae: float = 0.035
    max_edge_shift_px: float = 8.0
    min_depth_consistency: float = 0.94
    min_mask_coverage: float = 0.001
    max_mask_coverage: float = 0.55
    review_outside_mask_mae: float = 0.022
    review_edge_shift_px: float = 5.0
    review_depth_consistency: float = 0.965
