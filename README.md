# EstateEdit-Guard

A production-oriented prototype for **structure-preserving generative editing of real-estate photos**.

This repository is intentionally ~60% complete. It demonstrates the engineering approach I would use for a PropTech image-editing system while leaving out the expensive/company-specific parts such as proprietary data collection, domain LoRA training, production SAM2 segmentation, GPU queues, and cloud deployment.

## Implemented

- Python + PyTorch project structure
- Diffusers-based inpainting editor
- LoRA loading hook
- uploaded-mask workflow
- optional monocular depth estimation
- structure guard with out-of-mask drift, protected-edge displacement, depth consistency and mask checks
- pass / review / block decision logic
- FastAPI endpoint
- CLI edit runner
- benchmark runner
- synthetic unit tests
- lazy model loading

## Remaining ~40%

1. Train a real-estate LoRA on curated before/after and hard-negative architectural examples.
2. Replace uploaded masks with SAM2 / phrase grounding and explicit glass/window/mirror parsing.
3. Bind the VLM review interface to a concrete multimodal model and calibrate structured anomaly severity.
4. Add GPU queueing, batching, object storage, tracing, auth, retries, idempotency and cost accounting.
5. Build a real benchmark set with human preferences and slices for balconies, glass, mirrors, pools, windows and staging.

## Architecture

```text
source + mask + prompt
       |
       v
DiffusionInpaintEditor (+ LoRA)
       |
       v
generated image
       |
  +----+------------------+
  |                       |
  v                       v
Depth comparison      Edge comparison
  |                       |
  +-----------+-----------+
              v
        StructureGuard
              |
       pass/review/block
```

## Run

```bash
pip install -e .
python examples/make_synthetic_example.py
python -m estateedit_guard.scripts.run_edit \
  --image examples/living_room.png \
  --mask examples/chair_mask.png \
  --prompt "Remove the chair. Preserve windows, walls, floor and geometry." \
  --output runs/out.png \
  --no-depth
```

The first real diffusion run will require access to the configured Hugging Face model weights.

## API

```bash
uvicorn estateedit_guard.api:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/v1/edit \
  -F image=@examples/living_room.png \
  -F mask=@examples/chair_mask.png \
  -F 'prompt=Remove the chair while preserving architecture'
```

## Benchmark manifest

```json
{"id":"paris_living_001","image":"data/source.jpg","mask":"data/mask.png","prompt":"Remove the chair"}
```

```bash
python -m estateedit_guard.scripts.benchmark --manifest benchmark.jsonl --output results.jsonl
```

## Technical discussion points

- Why architectural consistency is different from generic image similarity.
- Why mask leakage around glass and mirrors is a high-risk failure mode.
- Why model selection should combine quality, latency, failure rate and cost/image.
- How LoRA training can improve style but still regress geometry.
- Why evaluation needs scene slices rather than only aggregate scores.
