"""Narrative generation for developer profiles and comparisons."""

from __future__ import annotations

from .models import DeveloperProfile, CodebaseProfile, ComparisonResult, DiversityResult, DimensionScores


# Descriptions for high/low ends of each dimension
DIMENSION_DESCRIPTIONS = {
    "abstraction_tendency": {
        "high": "designs from the top down with deep hierarchies and interfaces",
        "low": "writes flat, concrete code with minimal indirection",
    },
    "error_orientation": {
        "high": "handles edge cases exhaustively with defensive programming",
        "low": "focuses on the happy path with minimal error handling",
    },
    "naming_philosophy": {
        "high": "uses descriptive, sentence-like names that prioritize readability",
        "low": "uses short, concise names that prioritize brevity",
    },
    "control_flow_style": {
        "high": "prefers nested conditionals with single exit points",
        "low": "prefers early returns and guard clauses for linear flow",
    },
    "data_structure_choice": {
        "high": "defines custom types and enums for explicit domain modeling",
        "low": "relies on primitives and built-in collections for flexibility",
    },
    "state_management": {
        "high": "favors immutable patterns and functional chains",
        "low": "favors mutable, in-place transformations",
    },
    "decomposition_pattern": {
        "high": "breaks problems into many small, focused functions",
        "low": "implements logic in fewer, larger functions",
    },
    "comment_density": {
        "high": "provides frequent explanatory comments for internal documentation",
        "low": "lets the code speak for itself with minimal comments",
    },
}

# Personality archetypes based on dimension combinations
ARCHETYPES = {
    "maximalist": {
        "dimensions": {"abstraction_tendency": 0.7, "decomposition_pattern": 0.7, "error_orientation": 0.7},
        "description": "a maximalist who designs elaborate systems with thorough error handling",
        "review_tip": "Focus on whether abstractions earn their complexity and whether all error handling paths are necessary.",
    },
    "minimalist": {
        "dimensions": {"abstraction_tendency": 0.3, "error_orientation": 0.3, "comment_density": 0.3},
        "description": "a minimalist who writes lean, direct code",
        "review_tip": "Check for missing edge case handling and unhandled error paths.",
    },
    "architect": {
        "dimensions": {"abstraction_tendency": 0.8, "data_structure_choice": 0.8},
        "description": "an architect who models domains with rich type systems and hierarchies",
        "review_tip": "Verify that the domain model accurately reflects requirements and isn't over-engineered.",
    },
    "pragmatist": {
        "dimensions": {"abstraction_tendency": 0.3, "state_management": 0.3, "data_structure_choice": 0.3},
        "description": "a pragmatist who gets things done with simple, mutable structures",
        "review_tip": "Look for places where explicit types or immutability would prevent bugs.",
    },
    "guardian": {
        "dimensions": {"error_orientation": 0.8, "control_flow_style": 0.7},
        "description": "a guardian who defensively wraps code in error handling and nested checks",
        "review_tip": "Consider whether some guard conditions can be simplified and if all caught exceptions are handled meaningfully.",
    },
    "explorer": {
        "dimensions": {"error_orientation": 0.2, "decomposition_pattern": 0.7, "control_flow_style": 0.2},
        "description": "an explorer who rapidly decomposes problems with linear, guard-clause-heavy code",
        "review_tip": "Ensure error paths are considered and decomposition doesn't fragment logic unnecessarily.",
    },
}


def generate_profile_narrative(profile: DeveloperProfile) -> str:
    """Generate a narrative description of a developer's cognitive profile."""
    scores = profile.scores
    parts: list[str] = []

    # Identify strongest and weakest dimensions
    dim_dict = scores.to_dict()
    sorted_dims = sorted(dim_dict.items(), key=lambda x: abs(x[1] - 0.5), reverse=True)

    # Identify high dimensions (>0.65) and low dimensions (<0.35)
    high_dims = [(name, val) for name, val in dim_dict.items() if val > 0.65]
    low_dims = [(name, val) for name, val in dim_dict.items() if val < 0.35]

    identifier = profile.identifier

    # Start with archetype
    archetype = _identify_archetype(scores)
    if archetype:
        arch_info = ARCHETYPES[archetype]
        parts.append(f"{identifier} is {arch_info['description']}.")
    else:
        parts.append(f"{identifier} has a balanced cognitive style.")

    # Describe standout dimensions
    for name, val in high_dims:
        desc = DIMENSION_DESCRIPTIONS[name]["high"]
        parts.append(f"High {name.replace('_', ' ').title()} ({val:.2f}) — {identifier} {desc}.")

    for name, val in low_dims:
        desc = DIMENSION_DESCRIPTIONS[name]["low"]
        parts.append(f"Low {name.replace('_', ' ').title()} ({val:.2f}) — {identifier} {desc}.")

    # Add review tip based on archetype
    if archetype:
        parts.append(f"Review tip: {ARCHETYPES[archetype]['review_tip']}")
    elif high_dims or low_dims:
        parts.append("Consider their dimension extremes when reviewing their code.")

    return " ".join(parts)


def generate_codebase_narrative(profile: CodebaseProfile) -> str:
    """Generate a narrative for a codebase's personality."""
    scores = profile.scores
    dim_dict = scores.to_dict()

    parts: list[str] = []
    parts.append(f"The codebase at {profile.path} has the following cognitive fingerprint:")

    if profile.dominant_dimensions:
        dom_str = ", ".join(d.replace("_", " ").title() for d in profile.dominant_dimensions)
        parts.append(f"Dominant dimensions: {dom_str}.")

    if profile.outlier_dimensions:
        out_str = ", ".join(d.replace("_", " ").title() for d in profile.outlier_dimensions)
        parts.append(f"Outlier dimensions: {out_str}.")

    # Identify archetypal codebase
    high_abstraction = dim_dict["abstraction_tendency"] > 0.65
    low_decomposition = dim_dict["decomposition_pattern"] < 0.35

    if high_abstraction and low_decomposition:
        parts.append(
            "This suggests 'architecture astronauts' — grand designs with monolithic implementations."
        )
    elif dim_dict["error_orientation"] > 0.7 and dim_dict["comment_density"] > 0.7:
        parts.append(
            "This is a defensively-documented codebase — thorough but potentially verbose."
        )
    elif dim_dict["abstraction_tendency"] < 0.35 and dim_dict["decomposition_pattern"] > 0.65:
        parts.append(
            "This is a 'pragmatic decomposer' codebase — flat but well-factored."
        )

    num_contributors = len(profile.contributor_profiles)
    if num_contributors > 0:
        parts.append(f"Accumulated style from {num_contributors} contributor(s).")

    return " ".join(parts)


def generate_comparison_narrative(result: ComparisonResult) -> str:
    """Generate narrative for a developer comparison."""
    parts: list[str] = []

    a = result.profile_a.identifier
    b = result.profile_b.identifier

    parts.append(f"Comparison between {a} and {b}:")
    parts.append(f"Cosine similarity: {result.cosine_similarity:.3f}")

    if result.cosine_similarity > 0.9:
        parts.append("These developers have very similar cognitive styles.")
    elif result.cosine_similarity > 0.7:
        parts.append("These developers have moderately similar cognitive styles.")
    elif result.cosine_similarity > 0.4:
        parts.append("These developers have notably different cognitive styles.")
    else:
        parts.append("These developers have very different cognitive styles.")

    # Highlight biggest differences
    sorted_deltas = sorted(result.dimension_deltas.items(), key=lambda x: abs(x[1]), reverse=True)
    for name, delta in sorted_deltas[:3]:
        if abs(delta) > 0.15:
            dim_title = name.replace("_", " ").title()
            higher = a if delta > 0 else b
            parts.append(f"Biggest difference in {dim_title}: {higher} scores higher (Δ={delta:+.2f}).")

    return " ".join(parts)


def generate_diversity_narrative(result: DiversityResult) -> str:
    """Generate narrative for team diversity analysis."""
    parts: list[str] = []

    parts.append(f"Team '{result.team_name}' cognitive diversity analysis:")
    parts.append(f"Diversity score: {result.diversity_score:.2f} (0=no diversity, 1=maximum diversity)")

    if result.diversity_score > 0.7:
        parts.append("This team has high cognitive diversity — members cover a wide range of thinking styles.")
    elif result.diversity_score > 0.4:
        parts.append("This team has moderate cognitive diversity.")
    else:
        parts.append("This team has low cognitive diversity — members tend to think similarly.")

    if result.blind_spots:
        spots = ", ".join(s.replace("_", " ").title() for s in result.blind_spots)
        parts.append(f"Cognitive blind spots: {spots}.")

    if result.strengths:
        strs = ", ".join(s.replace("_", " ").title() for s in result.strengths)
        parts.append(f"Collective strengths: {strs}.")

    return " ".join(parts)


def _identify_archetype(scores: DimensionScores) -> str | None:
    """Identify the closest matching archetype for a profile."""
    best_archetype = None
    best_score = -1.0

    for name, arch in ARCHETYPES.items():
        match_score = 0.0
        count = 0
        for dim, threshold in arch["dimensions"].items():
            actual = getattr(scores, dim, 0.5)
            if threshold > 0.5 and actual > threshold:
                match_score += actual
            elif threshold < 0.5 and actual < threshold:
                match_score += (1.0 - actual)
            else:
                match_score -= 0.2
            count += 1

        avg_match = match_score / max(count, 1)
        if avg_match > best_score:
            best_score = avg_match
            best_archetype = name

    # Only return archetype if there's a reasonable match
    if best_score > 0.3:
        return best_archetype
    return None
