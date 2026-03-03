# src/annotator.py
"""
Video Annotation Module
Draws bounding boxes and labels on video frames
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging

from .tracker import TrackedObject
from .roles import RoleAssignment, Role

logger = logging.getLogger(__name__)


class VideoAnnotator:
    """
    Annotates video frames with detections and roles
    """

    # Color scheme (BGR format for OpenCV)
    COLORS = {
        Role.THREAT: (0, 0, 255),       # Red
        Role.HOSTAGE: (0, 255, 255),    # Yellow
        Role.BYSTANDER: (255, 0, 0),    # Blue
        Role.UNKNOWN: (128, 128, 128),  # Gray
        'weapon': (0, 165, 255),        # Orange
    }

    def __init__(
        self,
        font_scale: float = 0.6,
        thickness: int = 2,
        show_confidence: bool = True,
        show_track_id: bool = True,
        show_frame_number: bool = True
    ):
        """
        Initialize annotator

        Args:
            font_scale: Font size multiplier
            thickness: Line thickness for boxes
            show_confidence: Display confidence scores
            show_track_id: Display track IDs
            show_frame_number: Display frame counter
        """
        self.font_scale = font_scale
        self.thickness = thickness
        self.show_confidence = show_confidence
        self.show_track_id = show_track_id
        self.show_frame_number = show_frame_number
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        logger.info("VideoAnnotator initialized")

    def _draw_box_with_label(
        self,
        frame: np.ndarray,
        bbox: tuple,
        label: str,
        color: tuple,
        confidence: Optional[float] = None
    ):
        """Draw a bounding box with label"""
        x1, y1, x2, y2 = map(int, bbox)

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)

        # Prepare label text
        text = label
        if confidence is not None and self.show_confidence:
            text += f" {confidence:.2f}"

        # Calculate text size
        (text_width, text_height), baseline = cv2.getTextSize(
            text, self.font, self.font_scale, self.thickness
        )

        # Draw label background
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 4, y1),
            color,
            -1  # Filled
        )

        # Draw label text
        cv2.putText(
            frame,
            text,
            (x1 + 2, y1 - 5),
            self.font,
            self.font_scale,
            (255, 255, 255),  # White text
            self.thickness - 1
        )

    def annotate_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        role_assignments: Dict[int, RoleAssignment],
        weapons: Dict[int, TrackedObject],
        copy: bool = True
    ) -> np.ndarray:
        """
        Annotate a single frame with detections and roles

        Args:
            frame: Input BGR frame
            frame_number: Current frame number
            role_assignments: Person role assignments
            weapons: Weapon tracks
            copy: Whether to copy the frame first

        Returns:
            Annotated frame
        """
        if copy:
            frame = frame.copy()

        # Draw weapons first (so persons appear on top)
        for weapon_id, weapon in weapons.items():
            label = f"Weapon"
            if self.show_track_id:
                label = f"W{weapon_id}"

            self._draw_box_with_label(
                frame,
                weapon.bbox,
                label,
                self.COLORS['weapon'],
                weapon.confidence
            )

        # Draw persons with role colors
        for person_id, assignment in role_assignments.items():
            role_name = assignment.role.value
            color = self.COLORS.get(assignment.role, self.COLORS[Role.UNKNOWN])

            label = role_name
            if self.show_track_id:
                label = f"P{person_id}:{role_name}"

            self._draw_box_with_label(
                frame,
                assignment.bbox,
                label,
                color,
                assignment.confidence
            )

        # Draw frame number
        if self.show_frame_number:
            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (10, 30),
                self.font,
                self.font_scale,
                (0, 255, 0),  # Green
                self.thickness
            )

        # Draw legend
        self._draw_legend(frame)

        return frame

    def _draw_legend(self, frame: np.ndarray):
        """Draw color legend on frame"""
        legend_items = [
            ("Threat", self.COLORS[Role.THREAT]),
            ("Hostage", self.COLORS[Role.HOSTAGE]),
            ("Bystander", self.COLORS[Role.BYSTANDER]),
            ("Weapon", self.COLORS['weapon'])
        ]

        start_y = frame.shape[0] - 30 * len(legend_items) - 10

        for i, (label, color) in enumerate(legend_items):
            y = start_y + i * 30

            # Draw color box
            cv2.rectangle(frame, (10, y), (30, y + 20), color, -1)
            cv2.rectangle(frame, (10, y), (30, y + 20), (255, 255, 255), 1)

            # Draw label
            cv2.putText(
                frame,
                label,
                (40, y + 15),
                self.font,
                0.5,
                (255, 255, 255),
                1
            )


class VideoWriter:
    """
    Handles video output writing with memory efficiency
    """

    def __init__(
        self,
        output_path: str,
        fps: float,
        frame_size: Tuple[int, int],
        codec: str = 'mp4v'
    ):
        """
        Initialize video writer

        Args:
            output_path: Output video file path
            fps: Frames per second
            frame_size: (width, height)
            codec: Video codec (mp4v, XVID, etc.)
        """
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec

        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            frame_size
        )

        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {output_path}")

        self.frame_count = 0
        logger.info(f"VideoWriter initialized: {output_path} @ {fps}fps, {frame_size}")

    def write(self, frame: np.ndarray):
        """Write a single frame"""
        # Ensure correct size
        if (frame.shape[1], frame.shape[0]) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)

        self.writer.write(frame)
        self.frame_count += 1

    def release(self):
        """Release the video writer"""
        if self.writer is not None:
            self.writer.release()
            logger.info(f"Video saved: {self.output_path} ({self.frame_count} frames)")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoReader:
    """
    Memory-efficient video frame generator
    """

    def __init__(self, video_path: str):
        """
        Initialize video reader

        Args:
            video_path: Input video file path
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(
            f"VideoReader initialized: {video_path}, "
            f"{self.frame_count} frames @ {self.fps}fps, "
            f"{self.width}x{self.height}"
        )

    @property
    def frame_size(self) -> Tuple[int, int]:
        return (self.width, self.height)

    def __iter__(self):
        """Iterate over frames"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_number = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            yield frame_number, frame
            frame_number += 1

    def get_frame(self, frame_number: int) -> Optional[np.ndarray]:
        """Get a specific frame by number"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        """Release video capture"""
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __len__(self):
        return self.frame_count


def test_annotator():
    """Test annotation functions"""
    print("Testing VideoAnnotator...")

    # Create dummy frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (50, 50, 50)  # Dark gray background

    annotator = VideoAnnotator()

    # Create dummy assignments
    from .roles import RoleAssignment, Role
    from .tracker import TrackedObject
    from .detector import Detection

    assignments = {
        1: RoleAssignment(
            track_id=1, role=Role.THREAT, confidence=0.9,
            bbox=(100, 100, 200, 300), reason="Holding weapon"
        ),
        2: RoleAssignment(
            track_id=2, role=Role.HOSTAGE, confidence=0.75,
            bbox=(250, 100, 350, 300), reason="Near threat"
        ),
        3: RoleAssignment(
            track_id=3, role=Role.BYSTANDER, confidence=0.8,
            bbox=(450, 100, 550, 300), reason="Far from threat"
        )
    }

    weapons = {
        10: TrackedObject(
            track_id=10,
            detection=Detection(
                bbox=(150, 180, 190, 220), class_id=1,
                class_name='weapon', confidence=0.85, center=(170, 200)
            ),
            class_name='weapon'
        )
    }

    # Annotate
    annotated = annotator.annotate_frame(frame, 42, assignments, weapons)

    # Save test image
    cv2.imwrite('test_annotation.jpg', annotated)
    print("Test annotation saved to: test_annotation.jpg")
    print("Annotator test complete!")


if __name__ == "__main__":
    test_annotator()
