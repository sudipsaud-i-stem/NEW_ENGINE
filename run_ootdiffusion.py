"""Stage 4 launcher for the separately installed OOTDiffusion repository.

OOTDiffusion creates and consumes its own parser/OpenPose mask.  It does not
accept the Stage 3 IDM-VTON inpaint mask, so this launcher deliberately does
not pass that mask as though it were used by the model.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


CATEGORY_IDS = {
    "upper": 0,
    "upperbody": 0,
    "upper_body": 0,
    "lower": 1,
    "lowerbody": 1,
    "lower_body": 1,
    "dress": 2,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OOTDiffusion Stage 4")
    parser.add_argument("--person", required=True, help="Path to the person image")
    parser.add_argument("--garment", required=True, help="Path to the garment image")
    parser.add_argument(
        "--category",
        default="upper",
        choices=sorted(CATEGORY_IDS),
        help="OOTDiffusion garment category (default: upper)",
    )
    parser.add_argument(
        "--model-type",
        choices=("hd", "dc"),
        default="hd",
        help="Use hd for upper-body VITON-HD, dc for Dress Code (default: hd)",
    )
    parser.add_argument("--output", default="output/ootdiffusion", help="Output directory")
    parser.add_argument("--steps", type=int, default=20, help="Diffusion steps")
    parser.add_argument("--samples", type=int, default=1, help="Number of generated images")
    parser.add_argument("--scale", type=float, default=2.0, help="Image guidance scale")
    parser.add_argument("--seed", type=int, default=-1, help="Random seed; -1 is random")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU index")
    parser.add_argument(
        "--ootd-dir",
        default="vton_local_test/OOTDiffusion",
        help="OOTDiffusion checkout directory",
    )
    args = parser.parse_args()

    category_id = CATEGORY_IDS[args.category]
    if args.model_type == "hd" and category_id != 0:
        parser.error("OOTDiffusion hd supports only the upper-body category; use --model-type dc.")

    person = Path(args.person).resolve()
    garment = Path(args.garment).resolve()
    ootd_dir = Path(args.ootd_dir).resolve()
    runner = ootd_dir / "run" / "run_ootd.py"
    checkpoints = ootd_dir / "checkpoints"
    output_dir = Path(args.output).resolve()
    run_output = ootd_dir / "run" / "images_output"

    for label, path in (("person image", person), ("garment image", garment), ("OOTDiffusion runner", runner)):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    required_checkpoint_dirs = ("ootd", "humanparsing", "openpose", "clip-vit-large-patch14")
    missing = [name for name in required_checkpoint_dirs if not (checkpoints / name).exists()]
    if missing:
        parser.error(
            "OOTDiffusion checkpoints are missing: "
            + ", ".join(missing)
            + f". Download them from the official repository's Hugging Face link into {checkpoints}."
        )

    run_output.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "run_ootd.py",
        "--gpu_id", str(args.gpu_id),
        "--model_path", str(person),
        "--cloth_path", str(garment),
        "--model_type", args.model_type,
        "--category", str(category_id),
        "--step", str(args.steps),
        "--sample", str(args.samples),
        "--scale", str(args.scale),
        "--seed", str(args.seed),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=runner.parent, check=True)

    generated = sorted(run_output.glob(f"out_{args.model_type}_*.png"))
    if not generated:
        raise RuntimeError("OOTDiffusion completed without producing output images.")
    for image_path in generated:
        shutil.copy2(image_path, output_dir / image_path.name)
    print(f"Saved {len(generated)} generated image(s) to {output_dir}")


if __name__ == "__main__":
    main()
