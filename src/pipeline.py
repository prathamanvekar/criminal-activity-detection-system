# src/pipeline.py
"""
Main Processing Pipeline
Orchestrates detection, tracking, relation extraction, and role assignment
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, Callable
from tqdm import tqdm
import logging
from datetime import datetime

from .detector import WeaponDetector
from .tracker import SimpleTracker
from .relations import RelationExtractor
from .roles import RoleAssigner
from .annotator import VideoAnnotator, VideoReader, VideoWriter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ProcessingPipeline:
    """
    Complete video processing pipeline
    Handles detection → tracking → relations → roles → annotation
    """

    def __init__(
        self,
        model_path: str = 'weights/best.pt',
        confidence_threshold: float = 0.25,
        device: Optional[str] = None,
        use_half: bool = True
    ):
        """
        Initialize processing pipeline

        Args:
            model_path: Path to YOLO weights
            confidence_threshold: Detection confidence threshold
            device: 'cuda', 'cpu', or None for auto
            use_half: Use FP16 precision
        """
        logger.info("Initializing ProcessingPipeline...")

        # Initialize components
        self.detector = WeaponDetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            device=device,
            use_half=use_half
        )

        self.tracker = SimpleTracker(
            iou_threshold=0.3,
            max_age=30,
            min_hits=3
        )

        self.relation_extractor = RelationExtractor()
        self.role_assigner = RoleAssigner()
        self.annotator = VideoAnnotator()

        # Output storage
        self.roles_log: list = []
        self.relations_log: list = []

        logger.info("Pipeline initialization complete")

    def reset(self):
        """Reset pipeline state for new video"""
        self.tracker.reset()
        self.role_assigner.reset()
        self.roles_log.clear()
        self.relations_log.clear()
        self.detector.clear_memory()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int
    ) -> Tuple[np.ndarray, Dict, Dict]:
        """
        Process a single frame through the pipeline

        Args:
            frame: BGR image
            frame_number: Frame index

        Returns:
            Tuple of (annotated_frame, role_assignments, relations)
        """
        # Step 1: Detection
        detections = self.detector.detect(frame)

        # Step 2: Tracking
        tracks = self.tracker.update(detections)

        # Separate persons and weapons
        persons = {tid: t for tid, t in tracks.items() if t.class_name == 'person'}
        weapons = {tid: t for tid, t in tracks.items() if t.class_name == 'weapon'}

        # Step 3: Relation extraction
        relations = self.relation_extractor.extract_all_relations(tracks)

        # Step 4: Role assignment
        role_assignments = self.role_assigner.assign_roles(persons, weapons, relations)

        # Step 5: Annotation
        annotated_frame = self.annotator.annotate_frame(
            frame, frame_number, role_assignments, weapons
        )

        # Log results
        if role_assignments or weapons:
            self.roles_log.append(
                self.role_assigner.format_roles_text(frame_number, role_assignments, weapons)
            )

        if any(relations.values()):
            self.relations_log.append(
                self.relation_extractor.format_relations_text(frame_number, relations)
            )

        return annotated_frame, role_assignments, relations

    def process_video(
        self,
        input_path: str,
        output_dir: str,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[str, str]:
        """
        Process entire video file

        Args:
            input_path: Input video path
            output_dir: Output directory for results
            progress_callback: Optional callback(current_frame, total_frames)

        Returns:
            Dictionary with output file paths
        """
        logger.info(f"Processing video: {input_path}")

        # Reset state
        self.reset()

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Generate output filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_name = Path(input_path).stem

        output_video_path = os.path.join(output_dir, f"{video_name}_annotated_{timestamp}.mp4")
        roles_path = os.path.join(output_dir, f"{video_name}_roles_{timestamp}.txt")
        relations_path = os.path.join(output_dir, f"{video_name}_relations_{timestamp}.txt")

        # Open video reader
        with VideoReader(input_path) as reader:
            # Update relation extractor with frame size
            self.relation_extractor.update_frame_size(reader.width, reader.height)

            # Open video writer
            with VideoWriter(
                output_video_path,
                reader.fps,
                reader.frame_size
            ) as writer:

                # Process frames
                total_frames = len(reader)

                for frame_number, frame in tqdm(
                    reader,
                    total=total_frames,
                    desc="Processing frames"
                ):
                    # Process frame
                    annotated_frame, _, _ = self.process_frame(frame, frame_number)

                    # Write annotated frame
                    writer.write(annotated_frame)

                    # Call progress callback
                    if progress_callback:
                        progress_callback(frame_number + 1, total_frames)

                    # Clear CUDA cache periodically
                    if frame_number % 100 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()

        # Write text logs
        self._write_roles_file(roles_path)
        self._write_relations_file(relations_path)

        logger.info(f"Processing complete!")
        logger.info(f"  Annotated video: {output_video_path}")
        logger.info(f"  Roles log: {roles_path}")
        logger.info(f"  Relations log: {relations_path}")

        return {
            'video': output_video_path,
            'roles': roles_path,
            'relations': relations_path
        }

    def _write_roles_file(self, path: str):
        """Write roles log to file"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("ROLE ASSIGNMENTS LOG\n")
            f.write("=" * 50 + "\n\n")

            if self.roles_log:
                f.write("\n\n".join(self.roles_log))
            else:
                f.write("No persons detected in video.\n")

        logger.info(f"Roles file written: {path}")

    def _write_relations_file(self, path: str):
        """Write relations log to file"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("RELATIONS LOG\n")
            f.write("=" * 50 + "\n\n")

            if self.relations_log:
                f.write("\n\n".join(self.relations_log))
            else:
                f.write("No relations detected in video.\n")

        logger.info(f"Relations file written: {path}")


def main():
    """Test pipeline with a sample video"""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.pipeline <video_path>")
        print("Example: python -m src.pipeline test_video.mp4")
        return

    video_path = sys.argv[1]

    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        return

    # Initialize pipeline
    pipeline = ProcessingPipeline(
        model_path='weights/best.pt',
        confidence_threshold=0.25
    )

    # Process video
    output_dir = 'outputs'
    results = pipeline.process_video(video_path, output_dir)

    print("\nResults:")
    for key, path in results.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
