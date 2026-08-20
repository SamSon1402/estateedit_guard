from dataclasses import dataclass
from pathlib import Path
import time
import uuid
from PIL import Image
from estateedit_guard.config import GuardThresholds, ModelConfig
from estateedit_guard.guards.structure_guard import StructureGuard
from estateedit_guard.image_ops import save_image
from estateedit_guard.models.depth import MonocularDepthEstimator
from estateedit_guard.models.diffusion_editor import DiffusionInpaintEditor
from estateedit_guard.schemas import EditResult


@dataclass
class PipelineOptions:
    use_depth_guard: bool = True
    output_dir: Path = Path("runs")


class EstateEditPipeline:
    def __init__(self, model_config=None, guard_thresholds=None, options=None):
        self.model_config = model_config or ModelConfig()
        self.options = options or PipelineOptions()
        self.editor = DiffusionInpaintEditor(self.model_config)
        self.depth = MonocularDepthEstimator(self.model_config)
        self.guard = StructureGuard(guard_thresholds or GuardThresholds())

    def run(self, image: Image.Image, mask: Image.Image, prompt: str, *, lora_path=None, seed=42):
        image = image.convert("RGB")
        mask = mask.convert("L").resize(image.size, Image.Resampling.NEAREST)

        if lora_path:
            self.editor.load_lora(lora_path)

        source_depth = self.depth.predict(image) if self.options.use_depth_guard else None
        edited = self.editor.generate(image, mask, prompt, seed=seed)
        edited_depth = self.depth.predict(edited) if self.options.use_depth_guard else None

        report = self.guard.evaluate(
            image,
            edited,
            mask,
            source_depth=source_depth,
            edited_depth=edited_depth,
        )

        run_id = f"edt_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        output_path = self.options.output_dir / f"{run_id}.png"
        save_image(edited, output_path)

        return EditResult(
            run_id=run_id,
            output_path=output_path,
            report=report,
            model_id=self.editor.model_id,
            lora_path=lora_path,
        )
