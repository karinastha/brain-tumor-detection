"""Predict tumor / no tumor for one MRI image.

Example:
    python scripts/predict.py --image path/to/mri.jpg --model vgg16 --explain
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from brain_tumor_detection.cli import add_common_arguments, config_from_args
from brain_tumor_detection.data.preprocessing import InvalidImageError
from brain_tumor_detection.models import MODEL_NAMES
from brain_tumor_detection.pipelines.inference import ModelNotFoundError, ModelRegistry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument("--image", required=True, help="Path to an MRI image (jpg/png)")
    parser.add_argument("--model", choices=MODEL_NAMES, default="vgg16")
    parser.add_argument(
        "--threshold", type=float, default=None, help="Override the stored threshold"
    )
    parser.add_argument("--explain", action="store_true", help="Also write a Grad-CAM overlay PNG")
    parser.add_argument("--output-dir", default=None, help="Where to save the Grad-CAM overlay")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        predictor = ModelRegistry(cfg.path("models_dir"), cfg).get(args.model)
        result = predictor.predict(args.image, threshold=args.threshold, explain=args.explain)
    except (ModelNotFoundError, InvalidImageError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    payload = result.to_dict(include_images=False)
    if args.explain:
        out_dir = (
            Path(args.output_dir) if args.output_dir else cfg.path("reports_dir") / "predictions"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(args.image).stem}_{args.model}_gradcam.png"
        Image.fromarray(result.overlay).save(out_path)
        payload["explainability"]["saved_to"] = str(out_path)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
