"""Data models for Inkblot personality profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


@dataclass
class FunctionFeatures:
    """Features extracted from a single function/method."""

    name: str
    file_path: str = ""
    line_start: int = 0
    line_end: int = 0
    nesting_depth: int = 0
    num_return_statements: int = 0
    num_parameters: int = 0
    variable_name_lengths: List[int] = field(default_factory=list)
    num_comments: int = 0
    num_lines: int = 0
    cyclomatic_complexity: int = 1
    has_try_except: bool = False
    num_catch_blocks: int = 0
    num_assertions: int = 0
    num_optional_types: int = 0
    num_mutations: int = 0
    uses_early_return: bool = False
    uses_nested_conditionals: bool = False
    num_decorators: int = 0

    @property
    def avg_name_length(self) -> float:
        if not self.variable_name_lengths:
            return 0.0
        return sum(self.variable_name_lengths) / len(self.variable_name_lengths)

    @property
    def comment_to_code_ratio(self) -> float:
        if self.num_lines == 0:
            return 0.0
        return self.num_comments / self.num_lines


@dataclass
class ClassFeatures:
    """Features extracted from a single class."""

    name: str
    file_path: str = ""
    line_start: int = 0
    line_end: int = 0
    inheritance_depth: int = 0
    num_methods: int = 0
    is_abstract: bool = False
    num_class_vars: int = 0
    method_features: List[FunctionFeatures] = field(default_factory=list)
    num_decorators: int = 0
    uses_generic_types: bool = False


@dataclass
class FileFeatures:
    """Features extracted from a single source file."""

    file_path: str
    functions: List[FunctionFeatures] = field(default_factory=list)
    classes: List[ClassFeatures] = field(default_factory=list)
    total_lines: int = 0
    comment_lines: int = 0
    import_count: int = 0
    num_enums: int = 0
    num_dataclasses: int = 0
    num_type_aliases: int = 0
    num_interfaces: int = 0  # abstract base classes in Python

    @property
    def comment_ratio(self) -> float:
        if self.total_lines == 0:
            return 0.0
        return self.comment_lines / self.total_lines


@dataclass
class DimensionScores:
    """Scores (0-1) for each of the 8 Rorschach Dimensions."""

    abstraction_tendency: float = 0.5
    error_orientation: float = 0.5
    naming_philosophy: float = 0.5
    control_flow_style: float = 0.5
    data_structure_choice: float = 0.5
    state_management: float = 0.5
    decomposition_pattern: float = 0.5
    comment_density: float = 0.5

    DIMENSION_NAMES = [
        "abstraction_tendency",
        "error_orientation",
        "naming_philosophy",
        "control_flow_style",
        "data_structure_choice",
        "state_management",
        "decomposition_pattern",
        "comment_density",
    ]

    def to_vector(self) -> List[float]:
        return [
            self.abstraction_tendency,
            self.error_orientation,
            self.naming_philosophy,
            self.control_flow_style,
            self.data_structure_choice,
            self.state_management,
            self.decomposition_pattern,
            self.comment_density,
        ]

    def to_dict(self) -> Dict[str, float]:
        return {name: getattr(self, name) for name in self.DIMENSION_NAMES}

    @classmethod
    def from_vector(cls, vec: List[float]) -> "DimensionScores":
        return cls(**dict(zip(cls.DIMENSION_NAMES, vec)))


@dataclass
class DeveloperProfile:
    """A developer's cognitive style profile."""

    identifier: str
    scores: DimensionScores = field(default_factory=DimensionScores)
    commit_count: int = 0
    files_analyzed: int = 0
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    narrative: str = ""


@dataclass
class CodebaseProfile:
    """A codebase's accumulated personality profile."""

    path: str
    scores: DimensionScores = field(default_factory=DimensionScores)
    contributor_profiles: List[DeveloperProfile] = field(default_factory=list)
    files_analyzed: int = 0
    dominant_dimensions: List[str] = field(default_factory=list)
    outlier_dimensions: List[str] = field(default_factory=list)
    narrative: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class AttributionResult:
    """Result of attributing code to a developer."""

    mystery_scores: DimensionScores = field(default_factory=DimensionScores)
    best_match: Optional[str] = None
    similarity: float = 0.0
    all_similarities: Dict[str, float] = field(default_factory=dict)
    explanation: str = ""


@dataclass
class ComparisonResult:
    """Result of comparing two developers."""

    profile_a: DeveloperProfile = field(default_factory=lambda: DeveloperProfile(identifier="a"))
    profile_b: DeveloperProfile = field(default_factory=lambda: DeveloperProfile(identifier="b"))
    cosine_similarity: float = 0.0
    dimension_deltas: Dict[str, float] = field(default_factory=dict)
    narrative: str = ""


@dataclass
class DiversityResult:
    """Result of team cognitive diversity analysis."""

    team_name: str = ""
    members: List[str] = field(default_factory=list)
    avg_pairwise_distance: float = 0.0
    diversity_score: float = 0.0  # normalized 0-1
    blind_spots: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    member_profiles: List[DeveloperProfile] = field(default_factory=list)
    narrative: str = ""
