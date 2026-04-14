"""Tests for inkblot data models."""

import pytest
from inkblot.models import (
    FunctionFeatures,
    ClassFeatures,
    FileFeatures,
    DimensionScores,
    DeveloperProfile,
    CodebaseProfile,
    AttributionResult,
    ComparisonResult,
    DiversityResult,
)


class TestFunctionFeatures:
    def test_default_values(self):
        f = FunctionFeatures(name="test_func")
        assert f.name == "test_func"
        assert f.file_path == ""
        assert f.nesting_depth == 0
        assert f.variable_name_lengths == []

    def test_avg_name_length_empty(self):
        f = FunctionFeatures(name="f")
        assert f.avg_name_length == 0.0

    def test_avg_name_length(self):
        f = FunctionFeatures(name="f", variable_name_lengths=[3, 5, 10])
        assert f.avg_name_length == pytest.approx(6.0)

    def test_comment_to_code_ratio_zero_lines(self):
        f = FunctionFeatures(name="f", num_lines=0)
        assert f.comment_to_code_ratio == 0.0

    def test_comment_to_code_ratio(self):
        f = FunctionFeatures(name="f", num_lines=20, num_comments=5)
        assert f.comment_to_code_ratio == pytest.approx(0.25)


class TestClassFeatures:
    def test_default_values(self):
        c = ClassFeatures(name="MyClass")
        assert c.name == "MyClass"
        assert c.inheritance_depth == 0
        assert c.is_abstract is False
        assert c.method_features == []

    def test_with_methods(self):
        method = FunctionFeatures(name="do_stuff", num_lines=10)
        c = ClassFeatures(name="MyClass", method_features=[method], num_methods=1)
        assert c.num_methods == 1
        assert c.method_features[0].name == "do_stuff"


class TestFileFeatures:
    def test_default_values(self):
        f = FileFeatures(file_path="test.py")
        assert f.file_path == "test.py"
        assert f.functions == []
        assert f.classes == []
        assert f.total_lines == 0

    def test_comment_ratio_zero_lines(self):
        f = FileFeatures(file_path="test.py", total_lines=0)
        assert f.comment_ratio == 0.0

    def test_comment_ratio(self):
        f = FileFeatures(file_path="test.py", total_lines=100, comment_lines=20)
        assert f.comment_ratio == pytest.approx(0.2)


class TestDimensionScores:
    def test_default_values(self):
        s = DimensionScores()
        assert s.abstraction_tendency == 0.5
        assert s.error_orientation == 0.5
        for dim in DimensionScores.DIMENSION_NAMES:
            assert getattr(s, dim) == 0.5

    def test_custom_values(self):
        s = DimensionScores(abstraction_tendency=0.8, error_orientation=0.2)
        assert s.abstraction_tendency == 0.8
        assert s.error_orientation == 0.2

    def test_to_vector(self):
        s = DimensionScores()
        vec = s.to_vector()
        assert len(vec) == 8
        assert all(v == 0.5 for v in vec)

    def test_from_vector(self):
        vec = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        s = DimensionScores.from_vector(vec)
        assert s.abstraction_tendency == 0.1
        assert s.comment_density == 0.8

    def test_to_dict(self):
        s = DimensionScores(abstraction_tendency=0.9)
        d = s.to_dict()
        assert "abstraction_tendency" in d
        assert d["abstraction_tendency"] == 0.9
        assert len(d) == 8

    def test_roundtrip(self):
        original = DimensionScores(abstraction_tendency=0.3, naming_philosophy=0.7)
        vec = original.to_vector()
        restored = DimensionScores.from_vector(vec)
        for dim in DimensionScores.DIMENSION_NAMES:
            assert getattr(original, dim) == pytest.approx(getattr(restored, dim))


class TestDeveloperProfile:
    def test_default_values(self):
        p = DeveloperProfile(identifier="alice")
        assert p.identifier == "alice"
        assert p.commit_count == 0
        assert p.narrative == ""

    def test_timestamp_is_set(self):
        p = DeveloperProfile(identifier="bob")
        assert p.timestamp  # not empty


class TestCodebaseProfile:
    def test_default_values(self):
        p = CodebaseProfile(path="/tmp/test")
        assert p.path == "/tmp/test"
        assert p.contributor_profiles == []
        assert p.dominant_dimensions == []


class TestAttributionResult:
    def test_default_values(self):
        r = AttributionResult()
        assert r.best_match is None
        assert r.similarity == 0.0
        assert r.all_similarities == {}


class TestComparisonResult:
    def test_default_values(self):
        r = ComparisonResult()
        assert r.cosine_similarity == 0.0
        assert r.dimension_deltas == {}


class TestDiversityResult:
    def test_default_values(self):
        r = DiversityResult()
        assert r.team_name == ""
        assert r.blind_spots == []
        assert r.strengths == []
