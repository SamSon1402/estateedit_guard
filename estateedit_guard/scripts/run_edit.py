import argparse
from pathlib import Path
from estateedit_guard.image_ops import load_mask, load_rgb
from estateedit_guard.pipeline import EstateEditPipeline, PipelineOptions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lora")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-depth", action="store_true")
    args = p.parse_args()

    source = load_rgb(args.image)
    mask = load_mask(args.mask, source.size)
    target = Path(args.output)
    pipe = EstateEditPipeline(
        options=PipelineOptions(use_depth_guard=not args.no_depth, output_dir=target.parent)
    )
    result = pipe.run(source, mask, args.prompt, lora_path=args.lora, seed=args.seed)
    result.output_path.replace(target)
    print(result.report.model_dump_json(indent=2))
    print(f"saved: {target}")


if __name__ == "__main__":
    main()
