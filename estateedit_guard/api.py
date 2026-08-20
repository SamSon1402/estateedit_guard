import io
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from estateedit_guard.pipeline import EstateEditPipeline, PipelineOptions

app = FastAPI(title="EstateEdit-Guard", version="0.1.0")
pipeline = EstateEditPipeline(options=PipelineOptions(output_dir=Path("runs/api")))


def _read_image(data: bytes, mode: str):
    try:
        return Image.open(io.BytesIO(data)).convert(mode)
    except Exception as exc:
        raise HTTPException(400, f"Invalid image upload: {exc}") from exc


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/edit")
async def edit(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    prompt: str = Form(...),
    seed: int = Form(42),
    lora_path: str | None = Form(None),
):
    source = _read_image(await image.read(), "RGB")
    edit_mask = _read_image(await mask.read(), "L")
    result = pipeline.run(source, edit_mask, prompt, seed=seed, lora_path=lora_path)
    return {
        "run_id": result.run_id,
        "output_path": str(result.output_path),
        "model_id": result.model_id,
        "decision": result.report.decision,
        "metrics": result.report.metrics.model_dump(),
        "reasons": result.report.reasons,
    }
