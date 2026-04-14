"""Review guide generation — recommend review approach based on author profile."""

from __future__ import annotations

from .models import DeveloperProfile, DimensionScores
from .narrative import DIMENSION_DESCRIPTIONS, ARCHETYPES, _identify_archetype


# Review strategies keyed by dimension extremes
REVIEW_STRATEGIES = {
    "high_abstraction": {
        "focus": "whether abstractions earn their complexity",
        "questions": [
            "Does each interface/abstract class have multiple implementations?",
            "Could this hierarchy be flattened without losing clarity?",
            "Are the generic type parameters providing real value?",
        ],
    },
    "low_abstraction": {
        "focus": "missing opportunities for shared abstractions",
        "questions": [
            "Is there duplicated logic that could be extracted into a shared function?",
            "Would an enum or dataclass make this code more self-documenting?",
            "Are there complex conditionals that a type hierarchy could simplify?",
        ],
    },
    "high_error_orientation": {
        "focus": "whether error handling is excessive or meaningful",
        "questions": [
            "Are all caught exceptions handled meaningfully, or just silently swallowed?",
            "Could some try/except blocks be replaced with simpler validation?",
            "Is the defensive coding catching realistic failure modes?",
        ],
    },
    "low_error_orientation": {
        "focus": "missing error handling and edge cases",
        "questions": [
            "What happens if this function receives None or empty input?",
            "Are there I/O operations without error handling?",
            "Could invalid state propagate silently through the system?",
        ],
    },
    "high_naming": {
        "focus": "ensuring long names add clarity, not noise",
        "questions": [
            "Do the long names accurately describe behavior, or just restate types?",
            "Could some names be shortened without losing meaning?",
        ],
    },
    "low_naming": {
        "focus": "readability and self-documentation",
        "questions": [
            "Would a more descriptive name make this function's purpose clearer?",
            "Are abbreviations domain-standard or idiosyncratic?",
            "Could a future reader understand this variable without context?",
        ],
    },
    "high_control_flow": {
        "focus": "simplifying nested logic",
        "questions": [
            "Could nested conditionals be replaced with early returns?",
            "Is the single-exit-point pattern adding unnecessary nesting?",
            "Would guard clauses make the main logic path more visible?",
        ],
    },
    "low_control_flow": {
        "focus": "ensuring linear flow doesn't skip important checks",
        "questions": [
            "Do the early returns skip necessary cleanup?",
            "Is all state properly validated before the guard clause?",
        ],
    },
    "high_decomposition": {
        "focus": "whether small functions fragment logic",
        "questions": [
            "Does each small function represent a meaningful operation?",
            "Would combining some functions improve readability?",
            "Is the call chain too deep to follow?",
        ],
    },
    "low_decomposition": {
        "focus": "breaking down large functions",
        "questions": [
            "Could this long function be split into logical steps?",
            "Are there blocks of code that could be extracted as named helpers?",
            "Would extracting validation or transformation logic improve clarity?",
        ],
    },
}


class ReviewGuideGenerator:
    """Generate review recommendations based on a developer's cognitive profile."""

    def generate(self, profile: DeveloperProfile, pr_info: str = "") -> str:
        """Generate a review guide for a PR authored by the given developer.

        Args:
            profile: The PR author's developer profile
            pr_info: Optional PR identifier or description
        """
        scores = profile.scores
        dim_dict = scores.to_dict()

        parts: list[str] = []

        # Header
        if pr_info:
            parts.append(f"=== Review Guide for PR {pr_info} ===")
        else:
            parts.append(f"=== Review Guide for {profile.identifier} ===")

        # Archetype-based tip
        archetype = _identify_archetype(scores)
        if archetype:
            arch_info = ARCHETYPES[archetype]
            parts.append(f"\nAuthor archetype: {archetype.title()}")
            parts.append(f"  {arch_info['description']}.")
            parts.append(f"  Review tip: {arch_info['review_tip']}")

        # Dimension-specific strategies
        parts.append("\n--- Dimension-Specific Review Focus ---")

        for name, val in dim_dict.items():
            if val > 0.65:
                key = f"high_{name}"
                strategy = REVIEW_STRATEGIES.get(key)
                if strategy:
                    parts.append(
                        f"\nHigh {name.replace('_', ' ').title()} ({val:.2f}):"
                    )
                    parts.append(f"  Focus on {strategy['focus']}.")
                    parts.append("  Key questions:")
                    for q in strategy["questions"][:2]:
                        parts.append(f"    - {q}")

            elif val < 0.35:
                key = f"low_{name}"
                strategy = REVIEW_STRATEGIES.get(key)
                if strategy:
                    parts.append(
                        f"\nLow {name.replace('_', ' ').title()} ({val:.2f}):"
                    )
                    parts.append(f"  Focus on {strategy['focus']}.")
                    parts.append("  Key questions:")
                    for q in strategy["questions"][:2]:
                        parts.append(f"    - {q}")

        # Balanced dimensions
        balanced = [name for name, val in dim_dict.items() if 0.35 <= val <= 0.65]
        if balanced:
            balanced_str = ", ".join(n.replace("_", " ").title() for n in balanced)
            parts.append(f"\nBalanced dimensions (no special review focus needed): {balanced_str}")

        return "\n".join(parts)
