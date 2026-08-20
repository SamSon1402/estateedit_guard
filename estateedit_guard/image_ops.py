from pathlib import Path
import numpy as np
from PIL import Image


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask(path: str | Path, size=None) -> Image.Image:
    mask = Image.open(path).convert("L")
    return mask.resize(size, Image.Resampling.NEAREST) if size and mask.size != size else mask


def pil_to_float01(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image).astype(np.float32) / 255.0
    return arr[..., None] if arr.ndim == 2 else arr


def mask_to_bool(mask: Image.Image, threshold: int = 127) -> np.ndarray:
    return np.asarray(mask) > threshold


def mask_coverage(mask: Image.Image) -> float:
    return float(mask_to_bool(mask).mean())


def save_image(image: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path
