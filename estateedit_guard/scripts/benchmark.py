import argparse
import json
from pathlib import Path
import statistics
import time
from estateedit_guard.image_ops import load_mask, load_rgb
from estateedit_guard.pipeline import EstateEditPipeline, PipelineOptions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lora")
    p.add_argument("--no-depth", action="store_true")
    args = p.parse_args()

    output = Path(args.output)
    pipe = EstateEditPipeline(
        options=PipelineOptions(
            use_depth_guard=not args.no_depth,
            output_dir=output.parent / "benchmark_images",
        )
    )

    rows, latencies = [], []
    for line in Path(args.manifest).read_text().splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        image = load_rgb(sample["image"])
        mask = load_mask(sample["mask"], image.size)
        start = time.perf_counter()
        result = pipe.run(image, mask, sample["prompt"], lora_path=args.lora, seed=sample.get("seed", 42))
        latency = time.perf_counter() - start
        latencies.append(latency)
        rows.append({
            "id": sample["id"],
            "latency_s": round(latency, 3),
            "decision": result.report.decision.value,
            "metrics": result.report.metrics.model_dump(),
            "reasons": result.report.reasons,
        })

    output.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    if rows:
        print(json.dumps({
            "samples": len(rows),
            "median_latency_s": statistics.median(latencies),
            "pass_rate": sum(r["decision"] == "pass" for r in rows) / len(rows),
            "review_rate": sum(r["decision"] == "review" for r in rows) / len(rows),
            "block_rate": sum(r["decision"] == "block" for r in rows) / len(rows),
        }, indent=2))


if __name__ == "__main__":
    main()
