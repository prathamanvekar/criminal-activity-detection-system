# src/detector.py
"""
YOLOv8 Weapon Detection Wrapper
Optimized for RTX 3050 (6GB VRAM)
"""

import torch
import numpy as np
from ultralytics import YOLO
from dataclasses import dataclass
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single detection result"""
    bbox: tuple          # (x1, y1, x2, y2)
    class_id: int        # 0=person, 1=weapon
    class_name: str      # 'person' or 'weapon'
    confidence: float    # 0.0 to 1.0
    center: tuple        # (cx, cy)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


class WeaponDetector:
    """
    YOLOv8 detector wrapper optimized for RTX 3050
    """

    CLASS_NAMES = {0: 'person', 1: 'weapon'}

    def __init__(
        self,
        model_path: str = 'weights/best.pt',
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        use_half: bool = True  # FP16 for memory efficiency
    ):
        """
        Initialize detector

        Args:
            model_path: Path to trained YOLO weights
            confidence_threshold: Min confidence to keep detection
            iou_threshold: NMS IoU threshold
            device: 'cuda', 'cpu', or None for auto
            use_half: Use FP16 precision (recommended for RTX 3050)
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.use_half = use_half

        # Auto-select device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        logger.info(f"Loading model from {model_path}")
        logger.info(f"Device: {self.device}, FP16: {use_half}")

        # Load model
        self.model = YOLO(model_path)
        self.model.to(self.device)

        # Enable FP16 if using CUDA
        if self.use_half and self.device == 'cuda':
            self.model.model.half()
            logger.info("FP16 mode enabled")

        # Warmup inference
        self._warmup()

        logger.info("Detector initialized successfully")

    def _warmup(self):
        """Warmup inference to initialize CUDA kernels"""
        if self.device == 'cuda':
            logger.info("Running warmup inference...")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(dummy, verbose=False)
            torch.cuda.synchronize()

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a single frame

        Args:
            frame: BGR image (OpenCV format)

        Returns:
            List of Detection objects
        """
        detections = []

        # Run inference
        with torch.no_grad():
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False,
                half=self.use_half and self.device == 'cuda'
            )

        # Parse results
        for result in results:
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                continue

            for i in range(len(boxes)):
                # Get box coordinates
                xyxy = boxes.xyxy[i].cpu().numpy()
                x1, y1, x2, y2 = map(int, xyxy)

                # Get class and confidence
                class_id = int(boxes.cls[i].cpu().numpy())
                confidence = float(boxes.conf[i].cpu().numpy())
                class_name = self.CLASS_NAMES.get(class_id, 'unknown')

                # Calculate center
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                detection = Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    center=(cx, cy)
                )
                detections.append(detection)

        return detections

    def detect_batch(self, frames: List[np.ndarray], batch_size: int = 1) -> List[List[Detection]]:
        """
        Run detection on multiple frames

        Note: For RTX 3050, batch_size=1 is recommended

        Args:
            frames: List of BGR images
            batch_size: Batch size for inference

        Returns:
            List of detection lists (one per frame)
        """
        all_detections = []

        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]

            for frame in batch:
                detections = self.detect(frame)
                all_detections.append(detections)

            # Clear CUDA cache periodically
            if self.device == 'cuda' and i % 100 == 0:
                torch.cuda.empty_cache()

        return all_detections

    def get_persons(self, detections: List[Detection]) -> List[Detection]:
        """Filter to only person detections"""
        return [d for d in detections if d.class_name == 'person']

    def get_weapons(self, detections: List[Detection]) -> List[Detection]:
        """Filter to only weapon detections"""
        return [d for d in detections if d.class_name == 'weapon']

    def clear_memory(self):
        """Clear CUDA memory cache"""
        if self.device == 'cuda':
            torch.cuda.empty_cache()

    def __del__(self):
        """Cleanup on deletion"""
        self.clear_memory()


# Quick test function
def test_detector():
    """Test the detector with a dummy image"""
    import cv2

    print("Testing WeaponDetector...")

    # Create dummy image
    dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)

    # Initialize detector
    detector = WeaponDetector(
        model_path='weights/best.pt',
        confidence_threshold=0.25
    )

    # Run detection
    detections = detector.detect(dummy_frame)

    print(f"Detected {len(detections)} objects")
    for det in detections:
        print(f"  {det.class_name}: {det.confidence:.2f} at {det.bbox}")

    print("Test complete!")
    return detector


if __name__ == "__main__":
    test_detector()
