# src/tracker.py
"""
Simple IoU-based Object Tracker
Lightweight alternative to DeepSORT for RTX 3050
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import logging

from .detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Represents a tracked object across frames"""
    track_id: int
    detection: Detection
    class_name: str
    age: int = 0                    # Frames since creation
    hits: int = 1                   # Total detections matched
    misses: int = 0                 # Consecutive frames without match
    history: List[Tuple] = field(default_factory=list)  # Center point history

    def update(self, detection: Detection):
        """Update track with new detection"""
        self.detection = detection
        self.hits += 1
        self.misses = 0
        self.age += 1
        self.history.append(detection.center)
        # Keep last 30 positions
        if len(self.history) > 30:
            self.history.pop(0)

    def mark_missed(self):
        """Mark frame without detection"""
        self.misses += 1
        self.age += 1

    @property
    def is_confirmed(self) -> bool:
        """Track is confirmed after minimum hits"""
        return self.hits >= 3

    @property
    def bbox(self) -> tuple:
        return self.detection.bbox

    @property
    def center(self) -> tuple:
        return self.detection.center

    @property
    def confidence(self) -> float:
        return self.detection.confidence


class SimpleTracker:
    """
    IoU-based multi-object tracker
    Maintains consistent IDs across frames
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 30,          # Max frames to keep lost track
        min_hits: int = 3,          # Min hits to confirm track
        class_match: bool = True    # Only match same class
    ):
        """
        Initialize tracker

        Args:
            iou_threshold: Minimum IoU to match detection to track
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum detections to confirm a track
            class_match: Only match detections of same class
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.class_match = class_match

        self.tracks: Dict[int, TrackedObject] = {}
        self.next_id = 1
        self.frame_count = 0

        logger.info(f"Tracker initialized: IoU={iou_threshold}, max_age={max_age}")

    def reset(self):
        """Reset tracker state"""
        self.tracks.clear()
        self.next_id = 1
        self.frame_count = 0

    def _compute_iou(self, bbox1: tuple, bbox2: tuple) -> float:
        """Compute Intersection over Union between two boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # Intersection
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        inter_area = (xi2 - xi1) * (yi2 - yi1)

        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    def _compute_iou_matrix(
        self,
        detections: List[Detection],
        tracks: List[TrackedObject]
    ) -> np.ndarray:
        """Compute IoU matrix between detections and tracks"""
        n_det = len(detections)
        n_trk = len(tracks)

        iou_matrix = np.zeros((n_det, n_trk))

        for d, det in enumerate(detections):
            for t, trk in enumerate(tracks):
                # Check class match if required
                if self.class_match and det.class_name != trk.class_name:
                    iou_matrix[d, t] = 0.0
                else:
                    iou_matrix[d, t] = self._compute_iou(det.bbox, trk.bbox)

        return iou_matrix

    def _greedy_matching(
        self,
        iou_matrix: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Greedy matching algorithm
        Returns: (matches, unmatched_detections, unmatched_tracks)
        """
        n_det, n_trk = iou_matrix.shape

        matches = []
        unmatched_detections = list(range(n_det))
        unmatched_tracks = list(range(n_trk))

        if n_det == 0 or n_trk == 0:
            return matches, unmatched_detections, unmatched_tracks

        # Greedy matching: highest IoU first
        while True:
            # Find max IoU
            max_iou = self.iou_threshold
            max_d, max_t = -1, -1

            for d in unmatched_detections:
                for t in unmatched_tracks:
                    if iou_matrix[d, t] > max_iou:
                        max_iou = iou_matrix[d, t]
                        max_d, max_t = d, t

            if max_d == -1:
                break

            matches.append((max_d, max_t))
            unmatched_detections.remove(max_d)
            unmatched_tracks.remove(max_t)

        return matches, unmatched_detections, unmatched_tracks

    def update(self, detections: List[Detection]) -> Dict[int, TrackedObject]:
        """
        Update tracker with new detections

        Args:
            detections: List of detections for current frame

        Returns:
            Dictionary of track_id -> TrackedObject for current frame
        """
        self.frame_count += 1

        # Get list of active tracks
        track_list = list(self.tracks.values())
        track_ids = list(self.tracks.keys())

        if len(track_list) == 0:
            # No existing tracks - create new ones
            for det in detections:
                self._create_track(det)
        else:
            # Compute IoU matrix
            iou_matrix = self._compute_iou_matrix(detections, track_list)

            # Match detections to tracks
            matches, unmatched_dets, unmatched_trks = self._greedy_matching(iou_matrix)

            # Update matched tracks
            for d_idx, t_idx in matches:
                track_id = track_ids[t_idx]
                self.tracks[track_id].update(detections[d_idx])

            # Mark unmatched tracks as missed
            for t_idx in unmatched_trks:
                track_id = track_ids[t_idx]
                self.tracks[track_id].mark_missed()

            # Create new tracks for unmatched detections
            for d_idx in unmatched_dets:
                self._create_track(detections[d_idx])

        # Remove dead tracks
        self._remove_dead_tracks()

        # Return confirmed tracks only
        return {
            tid: track for tid, track in self.tracks.items()
            if track.is_confirmed or track.hits >= 1  # Include recent tracks
        }

    def _create_track(self, detection: Detection):
        """Create new track from detection"""
        track = TrackedObject(
            track_id=self.next_id,
            detection=detection,
            class_name=detection.class_name,
            history=[detection.center]
        )
        self.tracks[self.next_id] = track
        self.next_id += 1

    def _remove_dead_tracks(self):
        """Remove tracks that have been lost too long"""
        dead_tracks = [
            tid for tid, track in self.tracks.items()
            if track.misses > self.max_age
        ]
        for tid in dead_tracks:
            del self.tracks[tid]

    def get_track_by_id(self, track_id: int) -> Optional[TrackedObject]:
        """Get specific track by ID"""
        return self.tracks.get(track_id)

    def get_persons(self) -> Dict[int, TrackedObject]:
        """Get all person tracks"""
        return {
            tid: track for tid, track in self.tracks.items()
            if track.class_name == 'person'
        }

    def get_weapons(self) -> Dict[int, TrackedObject]:
        """Get all weapon tracks"""
        return {
            tid: track for tid, track in self.tracks.items()
            if track.class_name == 'weapon'
        }


def test_tracker():
    """Test tracker with dummy detections"""
    from .detector import Detection

    print("Testing SimpleTracker...")

    tracker = SimpleTracker(iou_threshold=0.3)

    # Simulate detections across frames
    frame1_detections = [
        Detection(bbox=(100, 100, 200, 300), class_id=0, class_name='person',
                  confidence=0.9, center=(150, 200)),
        Detection(bbox=(150, 150, 180, 200), class_id=1, class_name='weapon',
                  confidence=0.8, center=(165, 175))
    ]

    frame2_detections = [
        Detection(bbox=(105, 102, 205, 302), class_id=0, class_name='person',
                  confidence=0.88, center=(155, 202)),
        Detection(bbox=(155, 152, 185, 202), class_id=1, class_name='weapon',
                  confidence=0.75, center=(170, 177))
    ]

    # Update frame 1
    tracks1 = tracker.update(frame1_detections)
    print(f"Frame 1: {len(tracks1)} tracks")

    # Update frame 2
    tracks2 = tracker.update(frame2_detections)
    print(f"Frame 2: {len(tracks2)} tracks")

    for tid, track in tracks2.items():
        print(f"  Track {tid}: {track.class_name}, hits={track.hits}")

    print("Tracker test complete!")


if __name__ == "__main__":
    test_tracker()
