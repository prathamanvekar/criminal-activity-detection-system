# src/roles.py
"""
Role Assignment Module
Assigns Threat, Hostage, Bystander roles based on relations
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from enum import Enum
from collections import defaultdict
import logging

from .tracker import TrackedObject
from .relations import Relation, RelationExtractor

logger = logging.getLogger(__name__)


class Role(Enum):
    """Possible roles for persons"""
    THREAT = "Threat"
    HOSTAGE = "Hostage"
    BYSTANDER = "Bystander"
    UNKNOWN = "Unknown"


@dataclass
class RoleAssignment:
    """Role assignment for a tracked person"""
    track_id: int
    role: Role
    confidence: float
    bbox: tuple
    reason: str = ""

    def __str__(self):
        return f"Person_{self.track_id}: {self.role.value} ({self.confidence:.2f})"


class RoleAssigner:
    """
    Assigns criminal activity roles to tracked persons
    Based on weapon proximity and relationships
    """

    def __init__(
        self,
        threat_distance_threshold: float = 100.0,
        hostage_distance_threshold: float = 200.0,
        holding_confidence_threshold: float = 0.3,
        role_persistence_frames: int = 10
    ):
        """
        Initialize role assigner

        Args:
            threat_distance_threshold: Max distance to weapon for Threat role
            hostage_distance_threshold: Max distance to Threat for Hostage
            holding_confidence_threshold: Min confidence for "holding" relation
            role_persistence_frames: Frames to maintain role consistency
        """
        self.threat_distance_threshold = threat_distance_threshold
        self.hostage_distance_threshold = hostage_distance_threshold
        self.holding_confidence_threshold = holding_confidence_threshold
        self.role_persistence_frames = role_persistence_frames

        # Track role history for consistency
        self.role_history: Dict[int, List[Role]] = defaultdict(list)
        self.confirmed_threat_id: Optional[int] = None
        self.threat_lock_frames: int = 0

        logger.info("RoleAssigner initialized")

    def reset(self):
        """Reset role history"""
        self.role_history.clear()
        self.confirmed_threat_id = None
        self.threat_lock_frames = 0

    def _euclidean_distance(self, point1: tuple, point2: tuple) -> float:
        """Calculate Euclidean distance"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def _find_holding_person(
        self,
        contact_relations: List[Relation]
    ) -> Optional[int]:
        """Find person with highest confidence holding relation"""
        best_person = None
        best_confidence = self.holding_confidence_threshold

        for rel in contact_relations:
            if rel.relation_type == "holding" and rel.confidence > best_confidence:
                best_confidence = rel.confidence
                best_person = rel.subject_id

        return best_person

    def _find_closest_to_weapon(
        self,
        persons: Dict[int, TrackedObject],
        weapons: Dict[int, TrackedObject],
        exclude_ids: List[int] = None
    ) -> Tuple[Optional[int], float]:
        """Find person closest to any weapon"""
        if exclude_ids is None:
            exclude_ids = []

        min_distance = float('inf')
        closest_person = None

        for person_id, person in persons.items():
            if person_id in exclude_ids:
                continue

            for weapon in weapons.values():
                distance = self._euclidean_distance(person.center, weapon.center)
                if distance < min_distance:
                    min_distance = distance
                    closest_person = person_id

        return closest_person, min_distance

    def _find_closest_to_threat(
        self,
        persons: Dict[int, TrackedObject],
        threat_id: int,
        exclude_ids: List[int] = None
    ) -> Tuple[Optional[int], float]:
        """Find person closest to the threat"""
        if exclude_ids is None:
            exclude_ids = []

        if threat_id not in persons:
            return None, float('inf')

        threat = persons[threat_id]
        min_distance = float('inf')
        closest_person = None

        for person_id, person in persons.items():
            if person_id in exclude_ids or person_id == threat_id:
                continue

            distance = self._euclidean_distance(person.center, threat.center)
            if distance < min_distance:
                min_distance = distance
                closest_person = person_id

        return closest_person, min_distance

    def _get_stable_role(self, track_id: int, current_role: Role) -> Role:
        """Apply temporal smoothing to role assignment"""
        history = self.role_history[track_id]
        history.append(current_role)

        # Keep last N frames
        if len(history) > self.role_persistence_frames:
            history.pop(0)

        # Count role occurrences
        role_counts = defaultdict(int)
        for role in history:
            role_counts[role] += 1

        # Return most common role
        return max(role_counts.keys(), key=lambda r: role_counts[r])

    def assign_roles(
        self,
        persons: Dict[int, TrackedObject],
        weapons: Dict[int, TrackedObject],
        relations: Dict[str, List[Relation]]
    ) -> Dict[int, RoleAssignment]:
        """
        Assign roles to all tracked persons

        Args:
            persons: Dictionary of person tracks
            weapons: Dictionary of weapon tracks
            relations: Extracted relations dictionary

        Returns:
            Dictionary of track_id -> RoleAssignment
        """
        assignments = {}

        if not persons:
            return assignments

        # No weapons detected - everyone is bystander
        if not weapons:
            for person_id, person in persons.items():
                stable_role = self._get_stable_role(person_id, Role.BYSTANDER)
                assignments[person_id] = RoleAssignment(
                    track_id=person_id,
                    role=stable_role,
                    confidence=1.0,
                    bbox=person.bbox,
                    reason="No weapons detected"
                )
            self.confirmed_threat_id = None
            return assignments

        # Step 1: Find Threat
        threat_id = None
        threat_reason = ""
        threat_confidence = 0.0

        # Check for "holding" relation first
        holder_id = self._find_holding_person(relations.get('contact', []))

        if holder_id is not None and holder_id in persons:
            threat_id = holder_id
            threat_reason = "Holding weapon"
            threat_confidence = 0.95
        else:
            # Fall back to proximity
            closest_id, distance = self._find_closest_to_weapon(persons, weapons)
            if closest_id is not None and distance < self.threat_distance_threshold:
                threat_id = closest_id
                threat_reason = f"Closest to weapon ({distance:.0f}px)"
                threat_confidence = max(0.5, 1.0 - distance / self.threat_distance_threshold)

        # Apply threat lock for consistency
        if threat_id is not None:
            if self.confirmed_threat_id is None or self.threat_lock_frames <= 0:
                self.confirmed_threat_id = threat_id
                self.threat_lock_frames = self.role_persistence_frames
            elif self.confirmed_threat_id != threat_id:
                # Keep current threat if still valid
                if self.confirmed_threat_id in persons:
                    threat_id = self.confirmed_threat_id
                else:
                    self.confirmed_threat_id = threat_id
                    self.threat_lock_frames = self.role_persistence_frames

        self.threat_lock_frames = max(0, self.threat_lock_frames - 1)

        # Step 2: Find Hostage (closest to Threat, excluding Threat)
        hostage_id = None
        hostage_reason = ""
        hostage_confidence = 0.0

        if threat_id is not None:
            closest_to_threat, distance = self._find_closest_to_threat(
                persons, threat_id, exclude_ids=[threat_id]
            )
            if closest_to_threat is not None and distance < self.hostage_distance_threshold:
                hostage_id = closest_to_threat
                hostage_reason = f"Closest to Threat ({distance:.0f}px)"
                hostage_confidence = max(0.5, 1.0 - distance / self.hostage_distance_threshold)

        # Step 3: Assign roles
        for person_id, person in persons.items():
            if person_id == threat_id:
                role = Role.THREAT
                confidence = threat_confidence
                reason = threat_reason
            elif person_id == hostage_id:
                role = Role.HOSTAGE
                confidence = hostage_confidence
                reason = hostage_reason
            else:
                role = Role.BYSTANDER
                confidence = 0.8
                reason = "No threat indicators"

            # Apply temporal smoothing
            stable_role = self._get_stable_role(person_id, role)

            assignments[person_id] = RoleAssignment(
                track_id=person_id,
                role=stable_role,
                confidence=confidence,
                bbox=person.bbox,
                reason=reason
            )

        return assignments

    def format_roles_text(
        self,
        frame_number: int,
        assignments: Dict[int, RoleAssignment],
        weapons: Dict[int, TrackedObject]
    ) -> str:
        """Format role assignments as text for output file"""
        lines = [f"Frame {frame_number}:"]

        # Add person roles
        for person_id, assignment in sorted(assignments.items()):
            x1, y1, x2, y2 = assignment.bbox
            lines.append(
                f"  Person_{person_id}: ({x1},{y1},{x2},{y2}) - {assignment.role.value}"
            )

        # Add weapons
        for weapon_id, weapon in sorted(weapons.items()):
            x1, y1, x2, y2 = weapon.bbox
            lines.append(f"  Weapon_{weapon_id}: ({x1},{y1},{x2},{y2})")

        return "\n".join(lines)


def test_roles():
    """Test role assignment"""
    from .detector import Detection
    from .tracker import TrackedObject
    from .relations import RelationExtractor

    print("Testing RoleAssigner...")

    assigner = RoleAssigner()
    extractor = RelationExtractor()

    # Create test scenario: Person 1 holding weapon, Person 2 nearby, Person 3 far
    persons = {
        1: TrackedObject(
            track_id=1,
            detection=Detection(
                bbox=(100, 100, 200, 300), class_id=0,
                class_name='person', confidence=0.9, center=(150, 200)
            ),
            class_name='person'
        ),
        2: TrackedObject(
            track_id=2,
            detection=Detection(
                bbox=(220, 100, 320, 300), class_id=0,
                class_name='person', confidence=0.88, center=(270, 200)
            ),
            class_name='person'
        ),
        3: TrackedObject(
            track_id=3,
            detection=Detection(
                bbox=(500, 100, 600, 300), class_id=0,
                class_name='person', confidence=0.85, center=(550, 200)
            ),
            class_name='person'
        )
    }

    weapons = {
        10: TrackedObject(
            track_id=10,
            detection=Detection(
                bbox=(140, 180, 180, 220), class_id=1,
                class_name='weapon', confidence=0.8, center=(160, 200)
            ),
            class_name='weapon'
        )
    }

    all_tracks = {**persons, **weapons}
    relations = extractor.extract_all_relations(all_tracks)

    assignments = assigner.assign_roles(persons, weapons, relations)

    print("\nRole Assignments:")
    print(assigner.format_roles_text(1, assignments, weapons))

    print("\nRole assignment test complete!")


if __name__ == "__main__":
    test_roles()
