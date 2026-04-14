"""Codebase personality profiling — aggregate cognitive fingerprint of all contributors."""

from __future__ import annotations

import os
from typing import List

from .extractor import FeatureExtractor
from .models import CodebaseProfile, DeveloperProfile, DimensionScores
from .profiler import DeveloperProfiler
from .scorer import DimensionScorer
from .narrative import generate_codebase_narrative


class CodebaseProfiler:
    """Compute the aggregate cognitive fingerprint of a codebase."""

    def __init__(self) -> None:
        self.extractor = FeatureExtractor()
        self.scorer = DimensionScorer()
        self.dev_profiler = DeveloperProfiler()

    def profile_from_path(self, path: str) -> CodebaseProfile:
        """Profile a codebase from a directory path.

        Analyzes all Python files in the directory tree and computes
        aggregate dimension scores.
        """
        if os.path.isfile(path):
            file_features = [self.extractor.extract_file(path)]
        elif os.path.isdir(path):
            file_features = self.extractor.extract_directory(path)
        else:
            file_features = []

        scores = self.scorer.score_files(file_features)
        total_files = sum(1 for f in file_features if f.total_lines > 0)

        # Identify dominant and outlier dimensions
        dim_dict = scores.to_dict()
        sorted_dims = sorted(dim_dict.items(), key=lambda x: x[1], reverse=True)
        dominant = [name for name, val in sorted_dims[:3] if val > 0.55]
        mean_val = sum(dim_dict.values()) / len(dim_dict)
        outlier = [name for name, val in dim_dict.items() if abs(val - mean_val) > 0.2]

        profile = CodebaseProfile(
            path=path,
            scores=scores,
            files_analyzed=total_files,
            dominant_dimensions=dominant,
            outlier_dimensions=outlier,
        )
        profile.narrative = generate_codebase_narrative(profile)
        return profile

    def profile_with_contributors(
        self,
        path: str,
        contributor_profiles: List[DeveloperProfile],
    ) -> CodebaseProfile:
        """Profile a codebase with known contributor profiles.

        The aggregate score is a weighted average of contributor profiles,
        weighted by commit count.
        """
        if not contributor_profiles:
            return self.profile_from_path(path)

        total_commits = sum(p.commit_count for p in contributor_profiles)
        if total_commits == 0:
            total_commits = 1

        # Weighted average of contributor dimension vectors
        weighted_vector: List[float] = [0.0] * 8
        for prof in contributor_profiles:
            weight = prof.commit_count / total_commits
            vec = prof.scores.to_vector()
            for i in range(8):
                weighted_vector[i] += vec[i] * weight

        scores = DimensionScores.from_vector(weighted_vector)
        total_files = sum(p.files_analyzed for p in contributor_profiles)

        dim_dict = scores.to_dict()
        sorted_dims = sorted(dim_dict.items(), key=lambda x: x[1], reverse=True)
        dominant = [name for name, val in sorted_dims[:3] if val > 0.55]
        mean_val = sum(dim_dict.values()) / len(dim_dict)
        outlier = [name for name, val in dim_dict.items() if abs(val - mean_val) > 0.2]

        profile = CodebaseProfile(
            path=path,
            scores=scores,
            contributor_profiles=contributor_profiles,
            files_analyzed=total_files,
            dominant_dimensions=dominant,
            outlier_dimensions=outlier,
        )
        profile.narrative = generate_codebase_narrative(profile)
        return profile
