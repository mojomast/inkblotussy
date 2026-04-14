"""CLI interface for Inkblot — Rorschach Test for Code."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import __version__
from .models import (
    DeveloperProfile,
    DimensionScores,
)
from .extractor import FeatureExtractor
from .scorer import DimensionScorer
from .profiler import DeveloperProfiler
from .codebase import CodebaseProfiler
from .comparer import DeveloperComparer
from .fingerprint import FingerprintAttributor
from .review_guide import ReviewGuideGenerator
from .diversity import DiversityAnalyzer
from .radar import render_radar_chart, render_text_radar


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="inkblot",
        description="Inkblot — Rorschach Test for Code: Personality Profiling via Implementation Style",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # profile subcommand
    profile_parser = subparsers.add_parser("profile", help="Profile a developer's cognitive style")
    profile_parser.add_argument("--author", help="Author email/identifier for git-based profiling")
    profile_parser.add_argument("--path", help="Path to code to profile (file or directory)")
    profile_parser.add_argument("--last", default="6months", help="Time range for git log (default: 6months)")
    profile_parser.add_argument("--json", action="store_true", help="Output as JSON")
    profile_parser.add_argument("--chart", help="Path to save radar chart image (requires matplotlib)")
    profile_parser.add_argument("--repo", help="Git repository path (for --author profiling)")

    # compare subcommand
    compare_parser = subparsers.add_parser("compare", help="Compare two developers' cognitive styles")
    compare_parser.add_argument("profile_a", help="Path to first developer's code")
    compare_parser.add_argument("profile_b", help="Path to second developer's code")
    compare_parser.add_argument("--name-a", default="Developer A", help="Name for first developer")
    compare_parser.add_argument("--name-b", default="Developer B", help="Name for second developer")
    compare_parser.add_argument("--json", action="store_true", help="Output as JSON")

    # fingerprint subcommand
    fingerprint_parser = subparsers.add_parser("fingerprint", help="Analyze code for cognitive fingerprint")
    fingerprint_parser.add_argument("--path", required=True, help="Path to code to fingerprint")
    fingerprint_parser.add_argument("--json", action="store_true", help="Output as JSON")
    fingerprint_parser.add_argument("--chart", help="Path to save radar chart image")

    # attribute subcommand
    attribute_parser = subparsers.add_parser("attribute", help="Identify likely author of unattributed code")
    attribute_parser.add_argument("--path", required=True, help="Path to mystery code")
    attribute_parser.add_argument("--known", nargs="+", required=True,
                                   help="Paths to known developer code (format: name:path)")
    attribute_parser.add_argument("--json", action="store_true", help="Output as JSON")

    # review-guide subcommand
    review_parser = subparsers.add_parser("review-guide", help="Recommend review approach based on author profile")
    review_parser.add_argument("--author", help="Author email/identifier")
    review_parser.add_argument("--path", help="Path to author's code")
    review_parser.add_argument("--pr", default="", help="PR identifier for context")
    review_parser.add_argument("--repo", help="Git repository path")

    # diversity subcommand
    diversity_parser = subparsers.add_parser("diversity", help="Team cognitive diversity analysis")
    diversity_parser.add_argument("--team", default="team", help="Team name")
    diversity_parser.add_argument("--members", nargs="+", required=True,
                                   help="Paths to team members' code (format: name:path)")
    diversity_parser.add_argument("--json", action="store_true", help="Output as JSON")

    return parser


def _parse_name_path(spec: str):
    """Parse a name:path specification."""
    if ":" in spec:
        name, path = spec.split(":", 1)
        return name, path
    return spec, spec


def cmd_profile(args: argparse.Namespace) -> int:
    """Execute the profile command."""
    profiler = DeveloperProfiler()

    if getattr(args, "author", None) and getattr(args, "repo", None):
        profile = profiler.profile_from_git(
            identifier=args.author,
            repo_path=args.repo,
            last=getattr(args, "last", "6months"),
        )
    elif getattr(args, "path", None):
        path = args.path
        identifier = getattr(args, "author", None) or os.path.basename(os.path.abspath(path))
        profile = profiler.profile_from_path(identifier, path)
    else:
        print("Error: provide --path or --author with --repo", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        output = {
            "identifier": profile.identifier,
            "scores": profile.scores.to_dict(),
            "commit_count": profile.commit_count,
            "files_analyzed": profile.files_analyzed,
            "narrative": profile.narrative,
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n=== Cognitive Profile: {profile.identifier} ===\n")
        print(render_text_radar(profile.scores))
        print(f"\n{profile.narrative}\n")
        print(f"Files analyzed: {profile.files_analyzed}")

    # Optional chart
    chart_path = getattr(args, "chart", None)
    if chart_path:
        success = render_radar_chart(profile.scores, chart_path, title=f"Profile: {profile.identifier}")
        if success:
            print(f"Radar chart saved to {chart_path}")
        else:
            print("Note: matplotlib not available — radar chart not generated", file=sys.stderr)

    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Execute the compare command."""
    profiler = DeveloperProfiler()
    comparer = DeveloperComparer()

    profile_a = profiler.profile_from_path(args.name_a, args.profile_a)
    profile_b = profiler.profile_from_path(args.name_b, args.profile_b)

    result = comparer.compare(profile_a, profile_b)

    if getattr(args, "json", False):
        output = {
            "profile_a": {"identifier": profile_a.identifier, "scores": profile_a.scores.to_dict()},
            "profile_b": {"identifier": profile_b.identifier, "scores": profile_b.scores.to_dict()},
            "cosine_similarity": result.cosine_similarity,
            "dimension_deltas": result.dimension_deltas,
            "narrative": result.narrative,
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n=== Comparison: {profile_a.identifier} vs {profile_b.identifier} ===\n")
        print(f"Cosine Similarity: {result.cosine_similarity:.3f}")
        print("\nDimension Deltas:")
        for name, delta in result.dimension_deltas.items():
            label = name.replace("_", " ").title()
            bar = "+" if delta > 0 else ""
            print(f"  {label:25s} {bar}{delta:.3f}")
        print(f"\n{result.narrative}\n")

    return 0


def cmd_fingerprint(args: argparse.Namespace) -> int:
    """Execute the fingerprint command."""
    extractor = FeatureExtractor()
    scorer = DimensionScorer()

    path = args.path
    if os.path.isfile(path):
        features = [extractor.extract_file(path)]
    elif os.path.isdir(path):
        features = extractor.extract_directory(path)
    else:
        print(f"Error: path not found: {path}", file=sys.stderr)
        return 1

    scores = scorer.score_files(features)

    if getattr(args, "json", False):
        output = {"scores": scores.to_dict()}
        print(json.dumps(output, indent=2))
    else:
        print(f"\n=== Cognitive Fingerprint: {path} ===\n")
        print(render_text_radar(scores))

    chart_path = getattr(args, "chart", None)
    if chart_path:
        success = render_radar_chart(scores, chart_path, title=f"Fingerprint: {path}")
        if success:
            print(f"Radar chart saved to {chart_path}")
        else:
            print("Note: matplotlib not available — radar chart not generated", file=sys.stderr)

    return 0


def cmd_attribute(args: argparse.Namespace) -> int:
    """Execute the attribute command."""
    attributor = FingerprintAttributor()
    profiler = DeveloperProfiler()

    # Build known profiles
    known_profiles: List[DeveloperProfile] = []
    for spec in args.known:
        name, path = _parse_name_path(spec)
        profile = profiler.profile_from_path(name, path)
        known_profiles.append(profile)

    result = attributor.attribute(args.path, known_profiles)

    if getattr(args, "json", False):
        output = {
            "mystery_scores": result.mystery_scores.to_dict(),
            "best_match": result.best_match,
            "similarity": result.similarity,
            "all_similarities": result.all_similarities,
            "explanation": result.explanation,
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n=== Attribution Analysis: {args.path} ===\n")
        if result.best_match:
            print(f"Most likely author: {result.best_match} (similarity: {result.similarity:.3f})")
        print(f"\n{result.explanation}\n")
        print("All similarities:")
        for name, sim in sorted(result.all_similarities.items(), key=lambda x: -x[1]):
            print(f"  {name}: {sim:.3f}")

    return 0


def cmd_review_guide(args: argparse.Namespace) -> int:
    """Execute the review-guide command."""
    profiler = DeveloperProfiler()
    generator = ReviewGuideGenerator()

    if getattr(args, "author", None) and getattr(args, "repo", None):
        profile = profiler.profile_from_git(
            identifier=args.author,
            repo_path=args.repo,
        )
    elif getattr(args, "path", None):
        identifier = getattr(args, "author", None) or os.path.basename(os.path.abspath(args.path))
        profile = profiler.profile_from_path(identifier, args.path)
    else:
        print("Error: provide --path or --author with --repo", file=sys.stderr)
        return 1

    guide = generator.generate(profile, pr_info=getattr(args, "pr", ""))
    print(guide)
    return 0


def cmd_diversity(args: argparse.Namespace) -> int:
    """Execute the diversity command."""
    profiler = DeveloperProfiler()
    analyzer = DiversityAnalyzer()

    member_profiles: List[DeveloperProfile] = []
    for spec in args.members:
        name, path = _parse_name_path(spec)
        profile = profiler.profile_from_path(name, path)
        member_profiles.append(profile)

    result = analyzer.analyze(args.team, member_profiles)

    if getattr(args, "json", False):
        output = {
            "team_name": result.team_name,
            "diversity_score": result.diversity_score,
            "avg_pairwise_distance": result.avg_pairwise_distance,
            "blind_spots": result.blind_spots,
            "strengths": result.strengths,
            "narrative": result.narrative,
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n=== Team Diversity: {result.team_name} ===\n")
        print(f"Diversity Score: {result.diversity_score:.3f}")
        print(f"Avg Pairwise Distance: {result.avg_pairwise_distance:.3f}")
        if result.blind_spots:
            spots = ", ".join(s.replace("_", " ").title() for s in result.blind_spots)
            print(f"Blind Spots: {spots}")
        if result.strengths:
            strs = ", ".join(s.replace("_", " ").title() for s in result.strengths)
            print(f"Strengths: {strs}")
        print(f"\n{result.narrative}\n")

    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)

    command = getattr(args, "command", None)
    if not command:
        parser.print_help()
        return 0

    commands = {
        "profile": cmd_profile,
        "compare": cmd_compare,
        "fingerprint": cmd_fingerprint,
        "attribute": cmd_attribute,
        "review-guide": cmd_review_guide,
        "diversity": cmd_diversity,
    }

    handler = commands.get(command)
    if handler:
        return handler(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
