"""Fingerprint attribution — identify likely author of unattributed code."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from .extractor import FeatureExtractor
from .models import AttributionResult, DeveloperProfile, DimensionScores
from .scorer import DimensionScorer
from .comparer import cosine_similarity


class FingerprintAttributor:
    """Attribute unattributed code to the most likely known developer."""

    def __init__(self) -> None:
        self.extractor = FeatureExtractor()
        self.scorer = DimensionScorer()

    def attribute(
        self,
        path: str,
        known_profiles: List[DeveloperProfile],
    ) -> AttributionResult:
        """Attribute code at the given path to a known developer.

        Computes the mystery code's dimension scores and finds the nearest
        known developer using cosine similarity.
        """
        # Extract features from mystery code
        mystery_scores = self._score_path(path)

        if not known_profiles:
            return AttributionResult(
                mystery_scores=mystery_scores,
                best_match=None,
                similarity=0.0,
                explanation="No known developer profiles provided.",
            )

        # Compute similarities
        mystery_vec = mystery_scores.to_vector()
        similarities: Dict[str, float] = {}
        for prof in known_profiles:
            sim = cosine_similarity(mystery_vec, prof.scores.to_vector())
            similarities[prof.identifier] = sim

        # Find best match
        best_match = max(similarities, key=similarities.get)
        best_sim = similarities[best_match]

        # Generate explanation
        explanation = self._generate_explanation(
            mystery_scores, best_match, best_sim, known_profiles, similarities
        )

        return AttributionResult(
            mystery_scores=mystery_scores,
            best_match=best_match,
            similarity=best_sim,
            all_similarities=similarities,
            explanation=explanation,
        )

    def _score_path(self, path: str) -> DimensionScores:
        """Score a file or directory path."""
        import os
        if os.path.isfile(path):
            features = [self.extractor.extract_file(path)]
        elif os.path.isdir(path):
            features = self.extractor.extract_directory(path)
        else:
            return DimensionScores()
        return self.scorer.score_files(features)

    def _generate_explanation(
        self,
        mystery: DimensionScores,
        best_match: str,
        best_sim: float,
        known_profiles: List[DeveloperProfile],
        similarities: Dict[str, float],
    ) -> str:
        """Generate human-readable explanation for attribution."""
        # Find the match profile
        match_profile = next(
            (p for p in known_profiles if p.identifier == best_match), None
        )
        if not match_profile:
            return f"Best match: {best_match} (similarity: {best_sim:.3f})"

        # Identify which dimensions are most similar
        mystery_dict = mystery.to_dict()
        match_dict = match_profile.scores.to_dict()

        close_dims: list[str] = []
        for name in DimensionScores.DIMENSION_NAMES:
            diff = abs(mystery_dict[name] - match_dict[name])
            if diff < 0.15:
                close_dims.append(name.replace("_", " ").title())

        parts = [f"Attributed to {best_match} with cosine similarity {best_sim:.3f}."]

        if close_dims:
            parts.append(
                f"Matching dimensions: {', '.join(close_dims)}."
            )

        # Explain based on top matching features
        sorted_diffs = sorted(
            DimensionScores.DIMENSION_NAMES,
            key=lambda n: abs(mystery_dict[n] - match_dict[n]),
        )
        closest = sorted_diffs[0]
        parts.append(
            f"The {closest.replace('_', ' ')} pattern "
            f"(mystery: {mystery_dict[closest]:.2f}, "
            f"{best_match}: {match_dict[closest]:.2f}) "
            f"is the closest match."
        )

        return " ".join(parts)
