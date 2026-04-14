"""Tests for inkblot dimension scoring."""

import pytest
from inkblot.models import FileFeatures, FunctionFeatures, ClassFeatures, DimensionScores
from inkblot.scorer import DimensionScorer, _clamp, _sigmoid


class TestHelpers:
    def test_clamp_within_range(self):
        assert _clamp(0.5) == 0.5

    def test_clamp_below(self):
        assert _clamp(-0.5) == 0.0

    def test_clamp_above(self):
        assert _clamp(1.5) == 1.0

    def test_clamp_custom_range(self):
        assert _clamp(5, lo=0, hi=10) == 5
        assert _clamp(-1, lo=0, hi=10) == 0

    def test_sigmoid_midpoint(self):
        result = _sigmoid(0.5, midpoint=0.5)
        assert result == pytest.approx(0.5, abs=0.01)

    def test_sigmoid_high(self):
        result = _sigmoid(10.0, midpoint=0.0)
        assert result > 0.9

    def test_sigmoid_low(self):
        result = _sigmoid(-10.0, midpoint=0.0)
        assert result < 0.1

    def test_sigmoid_steepness(self):
        shallow = _sigmoid(1.0, midpoint=0.0, steepness=0.1)
        steep = _sigmoid(1.0, midpoint=0.0, steepness=10.0)
        assert steep > shallow  # Steeper = more decisive


class TestDimensionScorer:
    def setup_method(self):
        self.scorer = DimensionScorer()

    def test_empty_input(self):
        result = self.scorer.score_files([])
        assert isinstance(result, DimensionScores)
        # All defaults
        for dim in DimensionScores.DIMENSION_NAMES:
            assert getattr(result, dim) == 0.5

    def test_simple_file(self):
        func = FunctionFeatures(
            name="simple",
            num_lines=10,
            variable_name_lengths=[3, 5],
            has_try_except=False,
            uses_early_return=True,
            nesting_depth=1,
        )
        ff = FileFeatures(file_path="test.py", functions=[func], total_lines=10)
        result = self.scorer.score_files([ff])
        assert isinstance(result, DimensionScores)
        # Early return = low control flow style
        assert result.control_flow_style < 0.5

    def test_defensive_file(self):
        func = FunctionFeatures(
            name="safe",
            num_lines=20,
            has_try_except=True,
            num_catch_blocks=3,
            num_assertions=2,
            variable_name_lengths=[8, 12, 10],
        )
        ff = FileFeatures(file_path="safe.py", functions=[func], total_lines=20, comment_lines=5)
        result = self.scorer.score_files([ff])
        # Defensive code should have higher error orientation
        assert result.error_orientation > 0.3

    def test_abstract_class_scoring(self):
        cls = ClassFeatures(
            name="AbstractBase",
            is_abstract=True,
            uses_generic_types=True,
            inheritance_depth=2,
        )
        ff = FileFeatures(file_path="abstract.py", classes=[cls], total_lines=50, import_count=5)
        result = self.scorer.score_files([ff])
        # Abstract class = higher abstraction tendency
        assert result.abstraction_tendency > 0.3

    def test_no_classes_low_abstraction(self):
        func = FunctionFeatures(name="flat_func", num_lines=5)
        ff = FileFeatures(file_path="flat.py", functions=[func], total_lines=5)
        result = self.scorer.score_files([ff])
        assert result.abstraction_tendency < 0.3

    def test_comment_density_high(self):
        func = FunctionFeatures(
            name="documented",
            num_lines=20,
            num_comments=8,
        )
        ff = FileFeatures(file_path="doc.py", functions=[func], total_lines=30, comment_lines=12)
        result = self.scorer.score_files([ff])
        assert result.comment_density > 0.4

    def test_comment_density_low(self):
        func = FunctionFeatures(name="bare", num_lines=50, num_comments=0)
        ff = FileFeatures(file_path="bare.py", functions=[func], total_lines=50, comment_lines=0)
        result = self.scorer.score_files([ff])
        assert result.comment_density < 0.5

    def test_decomposition_many_small(self):
        funcs = [FunctionFeatures(name=f"f{i}", num_lines=5) for i in range(20)]
        ff = FileFeatures(file_path="many.py", functions=funcs, total_lines=100)
        result = self.scorer.score_files([ff])
        assert result.decomposition_pattern > 0.3

    def test_decomposition_few_large(self):
        funcs = [FunctionFeatures(name="big_func", num_lines=80)]
        ff = FileFeatures(file_path="big.py", functions=funcs, total_lines=80)
        result = self.scorer.score_files([ff])
        assert result.decomposition_pattern < 0.5

    def test_naming_philosophy_descriptive(self):
        func = FunctionFeatures(
            name="get_user_by_email_address",
            variable_name_lengths=[15, 20, 12],
        )
        ff = FileFeatures(file_path="desc.py", functions=[func], total_lines=10)
        result = self.scorer.score_files([ff])
        assert result.naming_philosophy > 0.4

    def test_naming_philosophy_terse(self):
        func = FunctionFeatures(
            name="f",
            variable_name_lengths=[1, 2, 1],
        )
        ff = FileFeatures(file_path="terse.py", functions=[func], total_lines=10)
        result = self.scorer.score_files([ff])
        assert result.naming_philosophy < 0.5

    def test_state_management_mutable(self):
        func = FunctionFeatures(name="mutator", num_mutations=5, num_lines=15)
        ff = FileFeatures(file_path="mut.py", functions=[func], total_lines=15)
        result = self.scorer.score_files([ff])
        # Many mutations = more mutable style = lower score
        assert result.state_management < 0.7

    def test_data_structure_with_enums(self):
        cls = ClassFeatures(name="MyEnum")
        ff = FileFeatures(
            file_path="types.py",
            classes=[cls],
            num_enums=3,
            num_dataclasses=2,
            total_lines=50,
        )
        result = self.scorer.score_files([ff])
        assert result.data_structure_choice > 0.3

    def test_multiple_files(self):
        f1 = FileFeatures(
            file_path="a.py",
            functions=[FunctionFeatures(name="fa", num_lines=5)],
            total_lines=10,
        )
        f2 = FileFeatures(
            file_path="b.py",
            functions=[FunctionFeatures(name="fb", num_lines=20, has_try_except=True)],
            total_lines=25,
        )
        result = self.scorer.score_files([f1, f2])
        assert isinstance(result, DimensionScores)
        # Combined: some error handling
        assert 0.0 <= result.error_orientation <= 1.0

    def test_scores_bounded(self):
        """All dimension scores must be between 0 and 1."""
        funcs = [FunctionFeatures(name=f"extreme_{i}", num_lines=i * 100, num_mutations=i * 10)
                 for i in range(1, 20)]
        ff = FileFeatures(file_path="extreme.py", functions=funcs, total_lines=2000, comment_lines=500)
        result = self.scorer.score_files([ff])
        for dim in DimensionScores.DIMENSION_NAMES:
            val = getattr(result, dim)
            assert 0.0 <= val <= 1.0, f"{dim}={val} is out of range"
