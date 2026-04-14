"""Developer comparison — compare cognitive styles of two developers."""

from __future__ import annotations

import math
from typing import Dict

from .models import ComparisonResult, DeveloperProfile, DimensionScores
from .narrative import generate_comparison_narrative


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def euclidean_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute Euclidean distance between two vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))


class DeveloperComparer:
    """Compare two developers' cognitive styles."""

    def compare(self, profile_a: DeveloperProfile, profile_b: DeveloperProfile) -> ComparisonResult:
        """Compare two developer profiles.

        Returns a ComparisonResult with similarity score and dimension deltas.
        """
        vec_a = profile_a.scores.to_vector()
        vec_b = profile_b.scores.to_vector()

        sim = cosine_similarity(vec_a, vec_b)

        # Compute dimension deltas (a - b)
        deltas: Dict[str, float] = {}
        for name in DimensionScores.DIMENSION_NAMES:
            val_a = getattr(profile_a.scores, name)
            val_b = getattr(profile_b.scores, name)
            deltas[name] = val_a - val_b

        result = ComparisonResult(
            profile_a=profile_a,
            profile_b=profile_b,
            cosine_similarity=sim,
            dimension_deltas=deltas,
        )
        result.narrative = generate_comparison_narrative(result)
        return result
