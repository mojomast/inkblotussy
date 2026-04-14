"""Radar chart generation — optional matplotlib-based visualization."""

from __future__ import annotations

import math
from typing import List, Optional

from .models import DimensionScores


def _try_import_matplotlib():
    """Try to import matplotlib, return None if not available."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


DIMENSION_LABELS = [
    "Abstraction\nTendency",
    "Error\nOrientation",
    "Naming\nPhilosophy",
    "Control Flow\nStyle",
    "Data Structure\nChoice",
    "State\nManagement",
    "Decomposition\nPattern",
    "Comment\nDensity",
]


def render_radar_chart(
    scores: DimensionScores,
    output_path: str,
    title: str = "Cognitive Profile",
    overlay_scores: Optional[DimensionScores] = None,
) -> bool:
    """Render a radar chart of dimension scores.

    Args:
        scores: Primary dimension scores to plot
        output_path: Path to save the chart image
        title: Chart title
        overlay_scores: Optional second profile to overlay for comparison

    Returns:
        True if chart was rendered, False if matplotlib is not available.
    """
    plt = _try_import_matplotlib()
    if plt is None:
        return False

    import numpy as np

    values = scores.to_vector()
    n = len(values)
    angles = [i / float(n) * 2 * math.pi for i in range(n)]
    values = values + values[:1]  # Close the polygon
    angles = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # Draw primary profile
    ax.plot(angles, values, "o-", linewidth=2, label=title, color="#2196F3")
    ax.fill(angles, values, alpha=0.25, color="#2196F3")

    # Draw overlay if provided
    if overlay_scores is not None:
        overlay_values = overlay_scores.to_vector()
        overlay_values = overlay_values + overlay_values[:1]
        ax.plot(angles, overlay_values, "o-", linewidth=2, label="Comparison", color="#FF5722")
        ax.fill(angles, overlay_values, alpha=0.15, color="#FF5722")

    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(DIMENSION_LABELS, size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], size=7)
    ax.set_title(title, size=14, pad=20)

    if overlay_scores is not None:
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def render_text_radar(scores: DimensionScores, width: int = 40) -> str:
    """Render a text-based radar chart for terminal output.

    Returns a string representation of the radar chart using ASCII art.
    """
    lines: list[str] = []
    lines.append("╔══════════════════════════════════════════╗")
    lines.append("║       COGNITIVE PROFILE RADAR CHART      ║")
    lines.append("╠══════════════════════════════════════════╣")

    dim_dict = scores.to_dict()
    for name, val in dim_dict.items():
        label = name.replace("_", " ").title()
        # Truncate or pad label to fit
        label = label[:20].ljust(20)
        filled = int(val * width)
        empty = width - filled
        bar = "█" * filled + "░" * empty
        lines.append(f"║ {label} {bar} {val:.2f} ║")

    lines.append("╚══════════════════════════════════════════╝")
    return "\n".join(lines)
