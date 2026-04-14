"""Team cognitive diversity analysis."""

from __future__ import annotations

import math
from itertools import combinations
from typing import List

from .models import DeveloperProfile, DimensionScores, DiversityResult
from .comparer import cosine_similarity, euclidean_distance
from .narrative import generate_diversity_narrative


class DiversityAnalyzer:
    """Analyze team cognitive diversity."""

    def analyze(
        self,
        team_name: str,
        member_profiles: List[DeveloperProfile],
    ) -> DiversityResult:
        """Analyze cognitive diversity of a team.

        Computes average pairwise distance in the 8-dimensional space.
        Identifies blind spots (dimensions where team clusters at one end)
        and strengths (dimensions with good spread).
        """
        if len(member_profiles) < 2:
            return DiversityResult(
                team_name=team_name,
                members=[p.identifier for p in member_profiles],
                avg_pairwise_distance=0.0,
                diversity_score=0.0,
                blind_spots=[],
                strengths=[],
                member_profiles=member_profiles,
            )

        # Compute pairwise distances
        pairwise_distances: List[float] = []
        for a, b in combinations(member_profiles, 2):
            dist = euclidean_distance(a.scores.to_vector(), b.scores.to_vector())
            pairwise_distances.append(dist)

        avg_distance = sum(pairwise_distances) / len(pairwise_distances)

        # Normalize diversity score to 0-1
        # Maximum possible distance in 8D space with each dimension 0-1 is sqrt(8)
        max_possible = math.sqrt(8)
        diversity_score = avg_distance / max_possible

        # Identify blind spots and strengths
        dim_stats = self._compute_dimension_stats(member_profiles)

        blind_spots: List[str] = []
        strengths: List[str] = []

        for name, (mean, std) in dim_stats.items():
            # Blind spot: low std (everyone similar) and mean is extreme
            if std < 0.12 and (mean > 0.7 or mean < 0.3):
                blind_spots.append(name)
            # Strength: reasonable spread (std > 0.15)
            elif std > 0.15:
                strengths.append(name)

        result = DiversityResult(
            team_name=team_name,
            members=[p.identifier for p in member_profiles],
            avg_pairwise_distance=avg_distance,
            diversity_score=diversity_score,
            blind_spots=blind_spots,
            strengths=strengths,
            member_profiles=member_profiles,
        )
        result.narrative = generate_diversity_narrative(result)
        return result

    def _compute_dimension_stats(
        self, profiles: List[DeveloperProfile]
    ) -> dict[str, tuple[float, float]]:
        """Compute mean and std for each dimension across team members."""
        stats = {}
        for name in DimensionScores.DIMENSION_NAMES:
            values = [getattr(p.scores, name) for p in profiles]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            std = math.sqrt(variance)
            stats[name] = (mean, std)
        return stats
