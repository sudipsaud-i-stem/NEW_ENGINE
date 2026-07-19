"""
Legacy alias — use stage3_preprocessing.PreprocessingProcessor instead.

Stage 3 was repurposed from ControlNet pose locking to full South-Asia preprocessing
(DWPose + Mask2Former dual-mask + ViT-Matting).
"""

from app.stages.stage3_preprocessing import PreprocessingProcessor

# Backward compatibility
PoseLocker = PreprocessingProcessor
