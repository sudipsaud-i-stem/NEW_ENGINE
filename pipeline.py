"""VTON Pipeline - Main Orchestrator
Runs Stages 1-3: Person Extractor -> Garment Extractor -> Mask Generator
Optimized for 6GB GPU with sequential model loading
"""
import argparse
import os

import torch

import config
from utils import log, print_gpu_status, ensure_dir


class VTONPipeline:
    """Main pipeline that orchestrates all stages.
    Sequential loading to fit in 6GB GPU.
    """
    def __init__(self, device=None):
        if device is None:
            device = config.DEVICE
        self.device = device
        from person_extractor import PersonExtractor
        from garment_extractor import GarmentExtractor
        from mask_generator import SmartMaskGenerator
        self.person_extractor = PersonExtractor(device)
        self.garment_extractor = GarmentExtractor(device)
        self.mask_generator = SmartMaskGenerator()
        self.results = {}

    def run(self, person_image_path, garment_image_path, output_dir=None, save_visualizations=True):
        log("\n" + "=" * 70)
        log("  VIRTUAL TRY-ON PIPELINE - STAGES 1-3")
        log("  Optimized for 6GB GPU - Sequential Model Loading")
        log("=" * 70)
        if output_dir is None:
            person_name = os.path.splitext(os.path.basename(person_image_path))[0]
            garment_name = os.path.splitext(os.path.basename(garment_image_path))[0]
            output_dir = os.path.join(config.OUTPUT_DIR, f"{person_name}_{garment_name}")
        ensure_dir(output_dir)
        log(f"\nOutput directory: {output_dir}")
        print_gpu_status()
        # STAGE 1
        log("\n" + "=" * 70)
        log("  STAGE 1: PERSON IMAGE UNDERSTANDING")
        log("=" * 70)
        person_results = self.person_extractor.extract(person_image_path)
        self.results["person"] = person_results
        if save_visualizations:
            person_vis_dir = os.path.join(output_dir, "stage1_person")
            self.person_extractor.visualize_all(person_results, person_vis_dir)
        self.person_extractor.unload_all()
        # STAGE 2
        log("\n" + "=" * 70)
        log("  STAGE 2: GARMENT IMAGE UNDERSTANDING")
        log("=" * 70)
        garment_results = self.garment_extractor.extract(garment_image_path)
        self.results["garment"] = garment_results
        if save_visualizations:
            garment_vis_dir = os.path.join(output_dir, "stage2_garment")
            self.garment_extractor.visualize_all(garment_results, garment_vis_dir)
            # Machine-readable attrs for glamtech hybrid handoff / analysis UI.
            try:
                import json
                attrs_path = os.path.join(garment_vis_dir, "attributes.json")
                with open(attrs_path, "w", encoding="utf-8") as f:
                    json.dump(garment_results.get("attributes") or {}, f, indent=2, default=str)
            except Exception as e:
                log(f"  Warning: could not save attributes.json: {e}")
        self.garment_extractor.unload_all()
        # STAGE 3
        log("\n" + "=" * 70)
        log("  STAGE 3: SMART MASK GENERATION")
        log("=" * 70)
        mask_results = self.mask_generator.generate(person_results, garment_results)
        self.results["mask"] = mask_results
        if save_visualizations:
            mask_vis_dir = os.path.join(output_dir, "stage3_mask")
            ensure_dir(mask_vis_dir)
            self.mask_generator.visualize(person_results["image"], mask_results,
                save_path=os.path.join(mask_vis_dir, "mask_visualization.png"))
            self.mask_generator.save_masks(mask_results, mask_vis_dir)
        # SUMMARY
        log("\n" + "=" * 70)
        log("  PIPELINE COMPLETE!")
        log("=" * 70)
        log(f"  Output saved to: {output_dir}")
        log(f"  Person image: {person_image_path}")
        log(f"  Garment image: {garment_image_path}")
        log(f"  Garment category: {garment_results['attributes']['category']}")
        log(f"  Editable region: {mask_results['stats']['editable_pct']}%")
        log("=" * 70)
        print_gpu_status()
        return self.results

    def run_stage1_only(self, person_image_path, output_dir=None):
        if output_dir is None:
            person_name = os.path.splitext(os.path.basename(person_image_path))[0]
            output_dir = os.path.join(config.OUTPUT_DIR, f"stage1_{person_name}")
        ensure_dir(output_dir)
        log("\n" + "=" * 70)
        log("  STAGE 1 ONLY: PERSON IMAGE UNDERSTANDING")
        log("=" * 70)
        person_results = self.person_extractor.extract(person_image_path)
        self.results["person"] = person_results
        person_vis_dir = os.path.join(output_dir, "stage1_person")
        self.person_extractor.visualize_all(person_results, person_vis_dir)
        self.person_extractor.unload_all()
        log(f"\nStage 1 complete! Output: {output_dir}")
        return person_results

    def run_stage2_only(self, garment_image_path, output_dir=None):
        if output_dir is None:
            garment_name = os.path.splitext(os.path.basename(garment_image_path))[0]
            output_dir = os.path.join(config.OUTPUT_DIR, f"stage2_{garment_name}")
        ensure_dir(output_dir)
        log("\n" + "=" * 70)
        log("  STAGE 2 ONLY: GARMENT IMAGE UNDERSTANDING")
        log("=" * 70)
        garment_results = self.garment_extractor.extract(garment_image_path)
        self.results["garment"] = garment_results
        garment_vis_dir = os.path.join(output_dir, "stage2_garment")
        self.garment_extractor.visualize_all(garment_results, garment_vis_dir)
        self.garment_extractor.unload_all()
        log(f"\nStage 2 complete! Output: {output_dir}")
        return garment_results

    def run_stage3_only(self, person_results, garment_results, output_dir=None):
        if output_dir is None:
            output_dir = os.path.join(config.OUTPUT_DIR, "stage3_mask_test")
        ensure_dir(output_dir)
        log("\n" + "=" * 70)
        log("  STAGE 3 ONLY: SMART MASK GENERATION")
        log("=" * 70)
        mask_results = self.mask_generator.generate(person_results, garment_results)
        self.results["mask"] = mask_results
        mask_vis_dir = os.path.join(output_dir, "stage3_mask")
        ensure_dir(mask_vis_dir)
        self.mask_generator.visualize(person_results["image"], mask_results,
            save_path=os.path.join(mask_vis_dir, "mask_visualization.png"))
        self.mask_generator.save_masks(mask_results, mask_vis_dir)
        log(f"\nStage 3 complete! Output: {output_dir}")
        return mask_results


def main():
    parser = argparse.ArgumentParser(description="VTON Pipeline - Stages 1-3")
    parser.add_argument("--person", "-p", type=str, required=True, help="Path to person image")
    parser.add_argument("--garment", "-g", type=str, required=True, help="Path to garment image")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output directory")
    parser.add_argument("--stage", "-s", type=str, default="all", choices=["all", "1", "2", "3"], help="Which stage to run")
    parser.add_argument("--device", "-d", type=str, default=None, choices=["cuda", "cpu"], help="Device to use")
    parser.add_argument("--no-vis", action="store_true", help="Skip saving visualizations")
    args = parser.parse_args()

    resolved_device = config.DEVICE
    if args.device is not None:
        if args.device == "cuda" and not torch.cuda.is_available():
            print("CUDA requested but not available; falling back to CPU")
            resolved_device = "cpu"
        else:
            resolved_device = args.device
    config.DEVICE = resolved_device

    pipeline = VTONPipeline(device=resolved_device)
    if args.stage == "all":
        pipeline.run(args.person, args.garment, args.output, not args.no_vis)
    elif args.stage == "1":
        pipeline.run_stage1_only(args.person, args.output)
    elif args.stage == "2":
        pipeline.run_stage2_only(args.garment, args.output)
    elif args.stage == "3":
        print("Stage 3 requires Stage 1 and 2 results. Run with --stage all first.")


if __name__ == "__main__":
    main()
