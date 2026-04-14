"""Developer profiling with exponential decay weighting."""

from __future__ import annotations

import math
import os
import subprocess
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

from .extractor import FeatureExtractor
from .models import DeveloperProfile, DimensionScores, FileFeatures
from .scorer import DimensionScorer
from .narrative import generate_profile_narrative


class DeveloperProfiler:
    """Build a cognitive profile for a developer."""

    def __init__(self) -> None:
        self.extractor = FeatureExtractor()
        self.scorer = DimensionScorer()

    def profile_from_files(
        self,
        identifier: str,
        file_features: List[FileFeatures],
        weights: Optional[List[float]] = None,
    ) -> DeveloperProfile:
        """Profile a developer from pre-extracted file features.

        Args:
            identifier: Developer identifier (email, name, etc.)
            file_features: List of FileFeatures from the developer's code
            weights: Optional per-file weights (e.g., recency-based)
        """
        if not file_features:
            return DeveloperProfile(
                identifier=identifier,
                scores=DimensionScores(),
                commit_count=0,
                files_analyzed=0,
            )

        if weights and len(weights) == len(file_features):
            # Weighted scoring: compute per-file scores, then average with weights
            weighted_scores = self._weighted_score(file_features, weights)
        else:
            scores = self.scorer.score_files(file_features)
            weighted_scores = scores

        total_files = sum(1 for f in file_features if f.total_lines > 0)
        profile = DeveloperProfile(
            identifier=identifier,
            scores=weighted_scores,
            commit_count=len(file_features),
            files_analyzed=total_files,
        )
        profile.narrative = generate_profile_narrative(profile)
        return profile

    def profile_from_path(
        self,
        identifier: str,
        path: str,
    ) -> DeveloperProfile:
        """Profile a developer from a directory of their code."""
        if os.path.isfile(path):
            file_features = [self.extractor.extract_file(path)]
        elif os.path.isdir(path):
            file_features = self.extractor.extract_directory(path)
        else:
            file_features = []

        return self.profile_from_files(identifier, file_features)

    def profile_from_git(
        self,
        identifier: str,
        repo_path: str,
        last: str = "6months",
    ) -> DeveloperProfile:
        """Profile a developer from their Git commits.

        Uses git log to find files modified by the author, then
        extracts features from those files with recency weighting.
        """
        file_paths = self._get_author_files(repo_path, identifier, last)
        if not file_paths:
            return DeveloperProfile(
                identifier=identifier,
                scores=DimensionScores(),
                commit_count=0,
                files_analyzed=0,
            )

        file_features: List[FileFeatures] = []
        for fpath in file_paths:
            full_path = os.path.join(repo_path, fpath)
            if os.path.isfile(full_path) and fpath.endswith(".py"):
                file_features.append(self.extractor.extract_file(full_path))

        # Compute recency weights using exponential decay
        weights = self._compute_recency_weights(repo_path, identifier, last, len(file_features))

        return self.profile_from_files(identifier, file_features, weights)

    def _weighted_score(
        self, file_features: List[FileFeatures], weights: List[float]
    ) -> DimensionScores:
        """Compute weighted dimension scores across files."""
        total_weight = sum(weights)
        if total_weight == 0:
            return self.scorer.score_files(file_features)

        # Score each file individually, then combine
        all_vectors: List[List[float]] = []
        for ff in file_features:
            scores = self.scorer.score_files([ff])
            all_vectors.append(scores.to_vector())

        # Weighted average
        avg_vector: List[float] = []
        for i in range(8):
            weighted_sum = sum(v[i] * w for v, w in zip(all_vectors, weights))
            avg_vector.append(weighted_sum / total_weight)

        return DimensionScores.from_vector(avg_vector)

    def _get_author_files(
        self, repo_path: str, author: str, last: str
    ) -> List[str]:
        """Get list of files modified by an author in recent history."""
        since_arg = self._parse_since(last)
        try:
            result = subprocess.run(
                ["git", "log", f"--author={author}", since_arg, "--name-only", "--pretty=format:", "--", "*.py"],
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0:
                return []
            files = set()
            for line in result.stdout.strip().split("\n"):
                line = line.strip()
                if line and not line.startswith("Merge"):
                    files.add(line)
            return sorted(files)
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []

    def _compute_recency_weights(
        self, repo_path: str, author: str, last: str, num_files: int
    ) -> List[float]:
        """Compute exponential decay weights based on file recency."""
        # Simple heuristic: uniform weights if we can't determine recency
        # In a full implementation, we'd check last-modified dates per file
        try:
            result = subprocess.run(
                ["git", "log", f"--author={author}", self._parse_since(last),
                 "--format=%ct", "--numstat"],
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0:
                return [1.0] * num_files
            now = datetime.now(timezone.utc).timestamp()
            lines = result.stdout.strip().split("\n")
            # Parse timestamps
            timestamps: List[float] = []
            for line in lines:
                line = line.strip()
                if line and line.isdigit() and len(line) >= 10:
                    timestamps.append(float(line))

            if not timestamps:
                return [1.0] * num_files

            # Exponential decay with half-life of 90 days
            half_life = 90 * 86400  # seconds
            max_ts = max(timestamps) if timestamps else now
            weights: List[float] = []
            for i in range(num_files):
                # Approximate: assign weights based on index
                if i < len(timestamps):
                    age = now - timestamps[i]
                else:
                    age = now - max_ts
                weight = math.exp(-0.693 * age / half_life)
                weights.append(max(weight, 0.1))
            return weights
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return [1.0] * num_files

    def _parse_since(self, last: str) -> str:
        """Parse a time range like '6months' into a git --since argument."""
        return f"--since={last}"
