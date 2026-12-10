"""Retargetable request-level routing with vector feedback."""

from .router import Descriptor, LinearBanditConfidence, Selection, SLAUCB, fixed_features

__all__ = ["Descriptor", "LinearBanditConfidence", "Selection", "SLAUCB", "fixed_features"]
