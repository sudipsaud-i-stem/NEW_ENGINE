#!/usr/bin/env python3
"""CLI for VTON prep with Florence-2 + SAM 2 Stage 4 co-editor."""

from __future__ import annotations

import argparse

from vton_prep import VtonPrepConfig, VtonPrepPipeline


def main() -> None:
    p = argparse.ArgumentParser(description="VTON mask prep (Florence+SAM2 Stage 4)")
    p.add_argument("image", type=str, help="Person image path")
    p.add_argument("-o", "--output", default="outputs", help="Output directory")
    p.add_argument(
        "-c",
        "--category",
        default="tops",
        choices=["tops", "bottoms", "one-pieces"],
    )
    p.add_argument("--disable-occluders", action="store_true")
    p.add_argument("--disable-florence", action="store_true")
    p.add_argument("--disable-sam2", action="store_true")
    p.add_argument("--disable-person-extract", action="store_true")
    p.add_argument("--no-birefnet", action="store_true", help="Skip BiRefNet; use SAM2/GrabCut")
    p.add_argument(
        "--florence-model",
        default="microsoft/Florence-2-base",
        help="Florence-2 model id (base recommended for 6GB)",
    )
    p.add_argument("--allow-trim", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    cfg = VtonPrepConfig(
        category=args.category,
        device=args.device,
        enable_person_extract=not args.disable_person_extract,
        use_birefnet=not args.no_birefnet,
        enable_occluders=not args.disable_occluders,
        enable_florence=not args.disable_florence,
        enable_sam2=not args.disable_sam2,
        florence_model=args.florence_model,
        add_only=not args.allow_trim,
    )
    pipe = VtonPrepPipeline(cfg)
    result = pipe.run(args.image, output_dir=args.output, category=args.category)
    nm = result.stage4.neck_metrics
    print("Done.")
    print(f"  Category         : {result.category}")
    print(f"  Person backend   : {result.person_backend}")
    print(f"  Editor backend   : {result.stage4.editor_backend}")
    print(f"  Florence tasks   : {len(result.stage4.florence_tasks)}")
    print(f"  Leakage init/final: {result.stage4.initial_leakage.score:.4f} / {result.stage4.final_leakage.score:.4f}")
    print(f"  Neck continuity  : {nm.get('neck_continuity', 0):.4f}")
    if result.debug_dir:
        print(f"  Outputs          : {result.debug_dir}")


if __name__ == "__main__":
    main()
