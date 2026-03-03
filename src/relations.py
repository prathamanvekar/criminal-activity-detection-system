# src/relations.py
"""
Geometric Relation Extraction Module
Computes spatial, attention, and contact relations between objects
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
import logging

from .tracker import TrackedObject

logger = logging.getLogger(__name__)


class SpatialRelation(Enum):
    """Spatial relationship types"""
    NEAR = "near"
    FAR = "far"
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    OVERLAPPING = "overlapping"


class ContactRelation(Enum):
    """Contact relationship types"""
    HOLDING = "holding"
    TOUCHING = "touching"
    NO_CONTACT = "no_contact"


class AttentionRelation(Enum):
    """Attention relationship types"""
    LOOKING_AT = "looking_at"
    FACING = "facing"
    NOT_FACING = "not_facing"


@dataclass
class Relation:
    """Represents a relation between two objects"""
    subject_id: int
    subject_type: str
    relation_type: str
    object_id: int
    object_type: str
    confidence: float = 1.0

    def __str__(self):
        return f"{self.subject_type}_{self.subject_id} -> {self.relation_type} -> {self.object_type}_{self.object_id}"



class RelationExtractor:
    """
    Extracts geometric relations between tracked objects
    Uses bounding box geometry for inference
    """

    def __init__(
        self,
        near_threshold: float = 150.0,      # Pixels for "near"
        far_threshold: float = 400.0,       # Pixels for "far"
        overlap_threshold: float = 0.15,    # IoU for "touching"
        holding_threshold: float = 0.3,     # IoU for "holding"
        frame_width: int = 1920,
        frame_height: int = 1080
    ):
        """
        Initialize relation extractor

        Args:
            near_threshold: Distance threshold for "near" relation
            far_threshold: Distance threshold for "far" relation
            overlap_threshold: IoU threshold for "touching"
            holding_threshold: IoU threshold for "holding"
            frame_width: Video frame width
            frame_height: Video frame height
        """
        self.near_threshold = near_threshold
        self.far_threshold = far_threshold
        self.overlap_threshold = overlap_threshold
        self.holding_threshold = holding_threshold
        self.frame_width = frame_width
        self.frame_height = frame_height

        logger.info(f"RelationExtractor initialized: near={near_threshold}px, far={far_threshold}px")

    def update_frame_size(self, width: int, height: int):
        """Update frame dimensions"""
        self.frame_width = width
        self.frame_height = height
        # Adjust thresholds based on frame size
        scale = (width + height) / (1920 + 1080)
        self.near_threshold = 150.0 * scale
        self.far_threshold = 400.0 * scale

    def _euclidean_distance(self, point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def _compute_iou(self, bbox1: tuple, bbox2: tuple) -> float:
        """Compute IoU between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        inter_area = (xi2 - xi1) * (yi2 - yi1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def _box_contains_center(self, container_bbox: tuple, point: Tuple[int, int]) -> bool:
        """Check if a point is inside a bounding box"""
        x1, y1, x2, y2 = container_bbox
        px, py = point
        return x1 <= px <= x2 and y1 <= py <= y2

    def _get_relative_position(
        self,
        subject_center: Tuple[int, int],
        object_center: Tuple[int, int]
    ) -> SpatialRelation:
        """Determine relative position (left/right/above/below)"""
        dx = object_center[0] - subject_center[0]
        dy = object_center[1] - subject_center[1]

        # Determine primary direction
        if abs(dx) > abs(dy):
            return SpatialRelation.RIGHT_OF if dx > 0 else SpatialRelation.LEFT_OF
        else:
            return SpatialRelation.BELOW if dy > 0 else SpatialRelation.ABOVE

    def extract_spatial_relations(
        self,
        tracks: Dict[int, TrackedObject]
    ) -> List[Relation]:
        """
        Extract spatial relations between all tracked objects

        Returns:
            List of spatial relations
        """
        relations = []
        track_list = list(tracks.items())

        for i, (id1, track1) in enumerate(track_list):
            for j, (id2, track2) in enumerate(track_list):
                if i >= j:  # Avoid duplicates and self-comparison
                    continue

                distance = self._euclidean_distance(track1.center, track2.center)
                iou = self._compute_iou(track1.bbox, track2.bbox)

                # Determine spatial relation
                if iou > 0.01:
                    rel_type = SpatialRelation.OVERLAPPING.value
                    confidence = min(1.0, iou * 2)
                elif distance < self.near_threshold:
                    rel_type = SpatialRelation.NEAR.value
                    confidence = 1.0 - (distance / self.near_threshold)
                elif distance > self.far_threshold:
                    rel_type = SpatialRelation.FAR.value
                    confidence = min(1.0, distance / self.far_threshold)
                else:
                    # Medium distance - use relative position
                    position = self._get_relative_position(track1.center, track2.center)
                    rel_type = position.value
                    confidence = 0.8

                relations.append(Relation(
                    subject_id=id1,
                    subject_type=track1.class_name,
                    relation_type=rel_type,
                    object_id=id2,
                    object_type=track2.class_name,
                    confidence=confidence
                ))

        return relations

    def extract_contact_relations(
        self,
        persons: Dict[int, TrackedObject],
        weapons: Dict[int, TrackedObject]
    ) -> List[Relation]:
        """
        Extract contact relations between persons and weapons

        Returns:
            List of contact relations
        """
        relations = []

        for person_id, person in persons.items():
            for weapon_id, weapon in weapons.items():
                iou = self._compute_iou(person.bbox, weapon.bbox)
                weapon_in_person = self._box_contains_center(person.bbox, weapon.center)

                if iou >= self.holding_threshold or weapon_in_person:
                    rel_type = ContactRelation.HOLDING.value
                    confidence = max(iou, 0.8 if weapon_in_person else 0.0)
                elif iou >= self.overlap_threshold:
                    rel_type = ContactRelation.TOUCHING.value
                    confidence = iou / self.holding_threshold
                else:
                    rel_type = ContactRelation.NO_CONTACT.value
                    confidence = 1.0 - iou

                relations.append(Relation(
                    subject_id=person_id,
                    subject_type='person',
                    relation_type=rel_type,
                    object_id=weapon_id,
                    object_type='weapon',
                    confidence=confidence
                ))

        return relations

    def extract_attention_relations(
        self,
        persons: Dict[int, TrackedObject]
    ) -> List[Relation]:
        """
        Extract attention/facing relations between persons
        Uses trajectory history for direction estimation

        Returns:
            List of attention relations
        """
        relations = []
        person_list = list(persons.items())

        for i, (id1, person1) in enumerate(person_list):
            for j, (id2, person2) in enumerate(person_list):
                if i >= j:
                    continue

                # Estimate facing direction from movement history
                facing_score = self._estimate_facing(person1, person2)

                if facing_score > 0.6:
                    rel_type = AttentionRelation.LOOKING_AT.value
                    confidence = facing_score
                elif facing_score > 0.3:
                    rel_type = AttentionRelation.FACING.value
                    confidence = facing_score
                else:
                    rel_type = AttentionRelation.NOT_FACING.value
                    confidence = 1.0 - facing_score

                relations.append(Relation(
                    subject_id=id1,
                    subject_type='person',
                    relation_type=rel_type,
                    object_id=id2,
                    object_type='person',
                    confidence=confidence
                ))

        return relations

    def _estimate_facing(self, person1: TrackedObject, person2: TrackedObject) -> float:
        """
        Estimate if person1 is facing person2 based on trajectory
        Returns confidence score 0-1
        """
        if len(person1.history) < 2:
            # Not enough history - use proximity as fallback
            distance = self._euclidean_distance(person1.center, person2.center)
            return max(0, 1 - distance / self.far_threshold)

        # Calculate movement direction
        recent = person1.history[-1]
        previous = person1.history[-2]

        move_dx = recent[0] - previous[0]
        move_dy = recent[1] - previous[1]

        # Direction to other person
        target_dx = person2.center[0] - person1.center[0]
        target_dy = person2.center[1] - person1.center[1]

        # Normalize vectors
        move_mag = np.sqrt(move_dx**2 + move_dy**2)
        target_mag = np.sqrt(target_dx**2 + target_dy**2)

        if move_mag < 1 or target_mag < 1:
            # Not moving - use proximity
            return 0.5

        # Cosine similarity
        cos_sim = (move_dx * target_dx + move_dy * target_dy) / (move_mag * target_mag)

        # Convert to 0-1 score
        return (cos_sim + 1) / 2

    def extract_all_relations(
        self,
        tracks: Dict[int, TrackedObject]
    ) -> Dict[str, List[Relation]]:
        """
        Extract all types of relations from tracks

        Returns:
            Dictionary with 'spatial', 'contact', 'attention' keys
        """
        persons = {tid: t for tid, t in tracks.items() if t.class_name == 'person'}
        weapons = {tid: t for tid, t in tracks.items() if t.class_name == 'weapon'}

        return {
            'spatial': self.extract_spatial_relations(tracks),
            'contact': self.extract_contact_relations(persons, weapons),
            'attention': self.extract_attention_relations(persons)
        }

    def format_relations_text(
        self,
        frame_number: int,
        relations: Dict[str, List[Relation]]
    ) -> str:
        """Format relations as text for output file"""
        lines = [f"Frame {frame_number}:"]

        all_relations = []
        for rel_type, rel_list in relations.items():
            all_relations.extend(rel_list)

        if not all_relations:
            lines.append("  No relations detected")
        else:
            for rel in all_relations:
                lines.append(f"  {rel}")

        return "\n".join(lines)


def test_relations():
    """Test relation extraction"""
    from .detector import Detection
    from .tracker import TrackedObject

    print("Testing RelationExtractor...")

    extractor = RelationExtractor()

    # Create dummy tracks
    tracks = {
        1: TrackedObject(
            track_id=1,
            detection=Detection(
                bbox=(100, 100, 200, 300), class_id=0,
                class_name='person', confidence=0.9, center=(150, 200)
            ),
            class_name='person',
            history=[(145, 195), (148, 198), (150, 200)]
        ),
        2: TrackedObject(
            track_id=2,
            detection=Detection(
                bbox=(160, 150, 190, 200), class_id=1,
                class_name='weapon', confidence=0.85, center=(175, 175)
            ),
            class_name='weapon',
            history=[(175, 175)]
        ),
        3: TrackedObject(
            track_id=3,
            detection=Detection(
                bbox=(400, 100, 500, 300), class_id=0,
                class_name='person', confidence=0.88, center=(450, 200)
            ),
            class_name='person',
            history=[(455, 195), (452, 198), (450, 200)]
        )
    }

    relations = extractor.extract_all_relations(tracks)

    print(f"Spatial relations: {len(relations['spatial'])}")
    print(f"Contact relations: {len(relations['contact'])}")
    print(f"Attention relations: {len(relations['attention'])}")

    print("\nAll relations:")
    print(extractor.format_relations_text(1, relations))

    print("\nRelation extraction test complete!")


if __name__ == "__main__":
    test_relations()
