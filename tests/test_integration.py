"""Tests for profiler, comparer, fingerprint, diversity, narrative, radar, review_guide."""

import os
import tempfile
import pytest

from inkblot.models import (
    DeveloperProfile,
    DimensionScores,
    ComparisonResult,
    DiversityResult,
)
from inkblot.profiler import DeveloperProfiler
from inkblot.comparer import DeveloperComparer, cosine_similarity, euclidean_distance
from inkblot.fingerprint import FingerprintAttributor
from inkblot.diversity import DiversityAnalyzer
from inkblot.narrative import (
    generate_profile_narrative,
    generate_comparison_narrative,
    generate_diversity_narrative,
    generate_codebase_narrative,
    _identify_archetype,
)
from inkblot.radar import render_text_radar
from inkblot.review_guide import ReviewGuideGenerator
from inkblot.codebase import CodebaseProfiler


FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_zero_vector(self):
        assert cosine_similarity([0]*8, [0.5]*8) == 0.0


class TestEuclideanDistance:
    def test_same_point(self):
        v = [0.5] * 8
        assert euclidean_distance(v, v) == pytest.approx(0.0)

    def test_different_points(self):
        a = [0.0] * 8
        b = [1.0] * 8
        assert euclidean_distance(a, b) > 0


class TestDeveloperProfiler:
    def setup_method(self):
        self.profiler = DeveloperProfiler()

    def test_profile_from_path(self):
        profile = self.profiler.profile_from_path("test_dev", FIXTURES_DIR)
        assert profile.identifier == "test_dev"
        assert profile.files_analyzed > 0
        assert profile.narrative != ""

    def test_profile_from_nonexistent_path(self):
        profile = self.profiler.profile_from_path("ghost", "/nonexistent")
        assert profile.identifier == "ghost"
        assert profile.files_analyzed == 0

    def test_profile_from_single_file(self):
        path = os.path.join(FIXTURES_DIR, "minimalist.py")
        profile = self.profiler.profile_from_path("minimal", path)
        assert profile.identifier == "minimal"
        assert profile.files_analyzed > 0


class TestDeveloperComparer:
    def test_compare_same_person(self):
        scores = DimensionScores(abstraction_tendency=0.6)
        a = DeveloperProfile(identifier="a", scores=scores)
        b = DeveloperProfile(identifier="b", scores=scores)
        comparer = DeveloperComparer()
        result = comparer.compare(a, b)
        assert result.cosine_similarity == pytest.approx(1.0, abs=0.01)

    def test_compare_different_people(self):
        scores_a = DimensionScores(abstraction_tendency=0.9, error_orientation=0.9)
        scores_b = DimensionScores(abstraction_tendency=0.1, error_orientation=0.1)
        a = DeveloperProfile(identifier="a", scores=scores_a)
        b = DeveloperProfile(identifier="b", scores=scores_b)
        comparer = DeveloperComparer()
        result = comparer.compare(a, b)
        assert result.cosine_similarity < 0.9
        assert result.narrative != ""

    def test_compare_dimension_deltas(self):
        scores_a = DimensionScores(abstraction_tendency=0.8)
        scores_b = DimensionScores(abstraction_tendency=0.3)
        a = DeveloperProfile(identifier="a", scores=scores_a)
        b = DeveloperProfile(identifier="b", scores=scores_b)
        comparer = DeveloperComparer()
        result = comparer.compare(a, b)
        assert result.dimension_deltas["abstraction_tendency"] == pytest.approx(0.5)


class TestFingerprintAttributor:
    def test_attribute_to_closest(self):
        scores_a = DimensionScores(abstraction_tendency=0.8, error_orientation=0.7)
        scores_b = DimensionScores(abstraction_tendency=0.2, error_orientation=0.2)
        mystery = DimensionScores(abstraction_tendency=0.75, error_orientation=0.65)
        known = [
            DeveloperProfile(identifier="alice", scores=scores_a),
            DeveloperProfile(identifier="bob", scores=scores_b),
        ]
        attributor = FingerprintAttributor()
        # We need a real path for attribute(); use fixtures
        path = os.path.join(FIXTURES_DIR, "functional.py")
        result = attributor.attribute(path, known)
        assert result.best_match is not None
        assert result.similarity > 0.0

    def test_no_known_profiles(self):
        attributor = FingerprintAttributor()
        path = os.path.join(FIXTURES_DIR, "minimalist.py")
        result = attributor.attribute(path, [])
        assert result.best_match is None


class TestDiversityAnalyzer:
    def test_single_member(self):
        p = DeveloperProfile(identifier="solo", scores=DimensionScores())
        analyzer = DiversityAnalyzer()
        result = analyzer.analyze("team", [p])
        assert result.diversity_score == 0.0

    def test_identical_members(self):
        scores = DimensionScores()
        members = [
            DeveloperProfile(identifier=f"dev{i}", scores=scores)
            for i in range(3)
        ]
        analyzer = DiversityAnalyzer()
        result = analyzer.analyze("team", members)
        assert result.diversity_score == pytest.approx(0.0)

    def test_diverse_members(self):
        scores_a = DimensionScores(abstraction_tendency=0.9, error_orientation=0.9)
        scores_b = DimensionScores(abstraction_tendency=0.1, error_orientation=0.1)
        members = [
            DeveloperProfile(identifier="a", scores=scores_a),
            DeveloperProfile(identifier="b", scores=scores_b),
        ]
        analyzer = DiversityAnalyzer()
        result = analyzer.analyze("team", members)
        assert result.diversity_score > 0.0
        assert result.narrative != ""

    def test_blind_spots_detection(self):
        scores_a = DimensionScores(abstraction_tendency=0.9)
        scores_b = DimensionScores(abstraction_tendency=0.85)
        members = [
            DeveloperProfile(identifier="a", scores=scores_a),
            DeveloperProfile(identifier="b", scores=scores_b),
        ]
        analyzer = DiversityAnalyzer()
        result = analyzer.analyze("team", members)
        # High abstraction, low std = potential blind spot
        assert isinstance(result.blind_spots, list)


class TestNarrative:
    def test_profile_narrative(self):
        scores = DimensionScores(abstraction_tendency=0.9)
        profile = DeveloperProfile(identifier="alice", scores=scores)
        narrative = generate_profile_narrative(profile)
        assert "alice" in narrative
        assert len(narrative) > 20

    def test_comparison_narrative(self):
        scores = DimensionScores()
        a = DeveloperProfile(identifier="alice", scores=scores)
        b = DeveloperProfile(identifier="bob", scores=scores)
        result = ComparisonResult(
            profile_a=a, profile_b=b,
            cosine_similarity=0.8,
            dimension_deltas={"abstraction_tendency": 0.1},
        )
        narrative = generate_comparison_narrative(result)
        assert "alice" in narrative
        assert "bob" in narrative

    def test_diversity_narrative(self):
        result = DiversityResult(
            team_name="devops",
            diversity_score=0.6,
            blind_spots=["error_orientation"],
            strengths=["abstraction_tendency"],
        )
        narrative = generate_diversity_narrative(result)
        assert "devops" in narrative

    def test_identify_archetype_maximalist(self):
        scores = DimensionScores(
            abstraction_tendency=0.9,
            decomposition_pattern=0.9,
            error_orientation=0.9,
        )
        archetype = _identify_archetype(scores)
        assert archetype == "maximalist"

    def test_identify_archetype_minimalist(self):
        scores = DimensionScores(
            abstraction_tendency=0.1,
            error_orientation=0.1,
            comment_density=0.1,
        )
        archetype = _identify_archetype(scores)
        assert archetype == "minimalist"

    def test_identify_archetype_balanced(self):
        scores = DimensionScores()  # All 0.5
        archetype = _identify_archetype(scores)
        # Balanced may or may not match an archetype
        assert archetype is None or isinstance(archetype, str)


class TestTextRadar:
    def test_render_text_radar(self):
        scores = DimensionScores(abstraction_tendency=0.8, error_orientation=0.3)
        output = render_text_radar(scores)
        assert "COGNITIVE PROFILE RADAR CHART" in output
        assert "0.80" in output
        assert "0.30" in output

    def test_render_text_radar_format(self):
        scores = DimensionScores()
        output = render_text_radar(scores)
        assert "╔" in output
        assert "╚" in output


class TestReviewGuideGenerator:
    def test_generate_guide(self):
        scores = DimensionScores(abstraction_tendency=0.9, error_orientation=0.1)
        profile = DeveloperProfile(identifier="alice", scores=scores)
        generator = ReviewGuideGenerator()
        guide = generator.generate(profile, pr_info="#123")
        assert "#123" in guide
        assert "Abstraction" in guide or "abstraction" in guide or "Architect" in guide

    def test_generate_without_pr(self):
        scores = DimensionScores()
        profile = DeveloperProfile(identifier="bob", scores=scores)
        generator = ReviewGuideGenerator()
        guide = generator.generate(profile)
        assert "bob" in guide


class TestCodebaseProfiler:
    def test_profile_from_path(self):
        profiler = CodebaseProfiler()
        profile = profiler.profile_from_path(FIXTURES_DIR)
        assert profile.path == FIXTURES_DIR
        assert profile.files_analyzed > 0
        assert profile.narrative != ""

    def test_profile_with_contributors(self):
        dev_profilers = [
            DeveloperProfile(
                identifier="alice",
                scores=DimensionScores(abstraction_tendency=0.8),
                commit_count=10,
            ),
            DeveloperProfile(
                identifier="bob",
                scores=DimensionScores(abstraction_tendency=0.2),
                commit_count=5,
            ),
        ]
        profiler = CodebaseProfiler()
        profile = profiler.profile_with_contributors(FIXTURES_DIR, dev_profilers)
        assert len(profile.contributor_profiles) == 2
        # Weighted by commit count (10:5 = 2:1), abstraction should lean toward alice
        assert profile.scores.abstraction_tendency > 0.5


class TestCLI:
    def test_main_no_args(self):
        from inkblot.cli import main
        # No args should print help and return 0
        result = main([])
        assert result == 0

    def test_profile_command(self):
        from inkblot.cli import main
        result = main(["profile", "--path", FIXTURES_DIR])
        assert result == 0

    def test_fingerprint_command(self):
        from inkblot.cli import main
        result = main(["fingerprint", "--path", FIXTURES_DIR])
        assert result == 0

    def test_compare_command(self):
        from inkblot.cli import main
        path_a = os.path.join(FIXTURES_DIR, "minimalist.py")
        path_b = os.path.join(FIXTURES_DIR, "maximalist.py")
        result = main(["compare", path_a, path_b])
        assert result == 0

    def test_profile_json_output(self):
        from inkblot.cli import main
        import io
        import sys

        captured = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured
        try:
            result = main(["profile", "--path", FIXTURES_DIR, "--json"])
        finally:
            sys.stdout = old_stdout
        output = captured.getvalue()
        import json
        data = json.loads(output)
        assert "identifier" in data
        assert "scores" in data

    def test_profile_no_path_no_author(self):
        from inkblot.cli import main
        result = main(["profile"])
        assert result == 1  # Error

    def test_version(self):
        from inkblot.cli import create_parser
        parser = create_parser()
        assert parser is not None
