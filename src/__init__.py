# src/__init__.py
"""
Criminal Activity Detection - Core Modules
"""

from .detector import WeaponDetector
from .tracker import SimpleTracker
from .relations import RelationExtractor
from .roles import RoleAssigner
from .annotator import VideoAnnotator
from .pipeline import ProcessingPipeline

__all__ = [
    'WeaponDetector',
    'SimpleTracker',
    'RelationExtractor',
    'RoleAssigner',
    'VideoAnnotator',
    'ProcessingPipeline'
]
