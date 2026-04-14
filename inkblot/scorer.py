"""Dimension scoring — compute 0-1 scores for each Rorschach Dimension."""

from __future__ import annotations

import math
from typing import List

from .models import FileFeatures, DimensionScores, FunctionFeatures, ClassFeatures


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _sigmoid(x: float, midpoint: float = 0.0, steepness: float = 1.0) -> float:
    """Sigmoid function for smooth normalization."""
    try:
        val = 1.0 / (1.0 + math.exp(-steepness * (x - midpoint)))
    except OverflowError:
        val = 0.0 if x < midpoint else 1.0
    return val


class DimensionScorer:
    """Score each of the 8 Rorschach Dimensions from extracted features."""

    def score_files(self, file_features: List[FileFeatures]) -> DimensionScores:
        """Compute dimension scores from a list of file features."""
        if not file_features:
            return DimensionScores()

        # Collect all function and class features
        all_functions: List[FunctionFeatures] = []
        all_classes: List[ClassFeatures] = []
        total_lines = 0
        total_comment_lines = 0
        total_imports = 0
        total_enums = 0
        total_dataclasses = 0
        total_type_aliases = 0
        total_interfaces = 0

        for ff in file_features:
            all_functions.extend(ff.functions)
            for cls in ff.classes:
                all_classes.append(cls)
                all_functions.extend(cls.method_features)
            total_lines += ff.total_lines
            total_comment_lines += ff.comment_lines
            total_imports += ff.import_count
            total_enums += ff.num_enums
            total_dataclasses += ff.num_dataclasses
            total_type_aliases += ff.num_type_aliases
            total_interfaces += ff.num_interfaces

        num_files = len(file_features)
        num_classes = len(all_classes)
        num_functions = len(all_functions)

        return DimensionScores(
            abstraction_tendency=self._score_abstraction(
                all_classes, num_files, total_interfaces, total_enums, total_dataclasses, total_type_aliases
            ),
            error_orientation=self._score_error_orientation(all_functions),
            naming_philosophy=self._score_naming(all_functions),
            control_flow_style=self._score_control_flow(all_functions),
            data_structure_choice=self._score_data_structure(
                all_classes, total_enums, total_dataclasses, total_type_aliases, num_functions
            ),
            state_management=self._score_state_management(all_functions),
            decomposition_pattern=self._score_decomposition(all_functions, total_lines),
            comment_density=self._score_comment_density(
                all_functions, total_lines, total_comment_lines
            ),
        )

    def _score_abstraction(
        self,
        classes: List[ClassFeatures],
        num_files: int,
        num_interfaces: int,
        num_enums: int,
        num_dataclasses: int,
        num_type_aliases: int,
    ) -> float:
        """Abstraction Tendency: comfort with indirection.

        High = deep hierarchies, interfaces, abstract classes, generic types.
        Low = flat, concrete code.
        """
        if not classes:
            # No classes at all — very low abstraction
            # But check for type aliases
            if num_type_aliases > 0:
                return _sigmoid(num_type_aliases / max(num_files, 1), midpoint=0.3, steepness=3.0)
            return 0.15

        avg_inheritance_depth = sum(c.inheritance_depth for c in classes) / len(classes)
        abstract_ratio = sum(1 for c in classes if c.is_abstract) / len(classes)
        generic_ratio = sum(1 for c in classes if c.uses_generic_types) / len(classes)

        # Weighted combination
        score = (
            0.3 * _sigmoid(avg_inheritance_depth, midpoint=1.5, steepness=1.5)
            + 0.3 * abstract_ratio
            + 0.2 * generic_ratio
            + 0.2 * _sigmoid((num_interfaces + num_type_aliases) / max(len(classes), 1), midpoint=0.3, steepness=2.0)
        )
        return _clamp(score)

    def _score_error_orientation(self, functions: List[FunctionFeatures]) -> float:
        """Error Orientation: risk tolerance vs. paranoia.

        High = defensive, exhaustive handling.
        Low = happy path focus.
        """
        if not functions:
            return 0.5

        total_funcs = len(functions)
        try_ratio = sum(1 for f in functions if f.has_try_except) / total_funcs
        avg_catch = sum(f.num_catch_blocks for f in functions) / total_funcs
        avg_assertions = sum(f.num_assertions for f in functions) / total_funcs
        avg_optional = sum(f.num_optional_types for f in functions) / total_funcs

        score = (
            0.35 * try_ratio
            + 0.25 * _sigmoid(avg_catch, midpoint=1.0, steepness=2.0)
            + 0.2 * _sigmoid(avg_assertions, midpoint=0.5, steepness=2.0)
            + 0.2 * _sigmoid(avg_optional, midpoint=0.5, steepness=2.0)
        )
        return _clamp(score)

    def _score_naming(self, functions: List[FunctionFeatures]) -> float:
        """Naming Philosophy: audience assumption.

        High = descriptive, sentence-like names.
        Low = short, cryptic names.
        """
        if not functions:
            return 0.5

        # Function name lengths
        func_name_lengths = [len(f.name) for f in functions]
        avg_func_name = sum(func_name_lengths) / len(func_name_lengths) if func_name_lengths else 0

        # Variable name lengths
        all_var_lengths: List[int] = []
        for f in functions:
            all_var_lengths.extend(f.variable_name_lengths)

        avg_var_name = sum(all_var_lengths) / len(all_var_lengths) if all_var_lengths else 0

        # Parameter name lengths handled via avg_name_length property
        score = (
            0.5 * _sigmoid(avg_func_name, midpoint=10.0, steepness=0.3)
            + 0.5 * _sigmoid(avg_var_name, midpoint=8.0, steepness=0.4)
        )
        return _clamp(score)

    def _score_control_flow(self, functions: List[FunctionFeatures]) -> float:
        """Control Flow Style: linear vs. hierarchical thinking.

        High = nested conditionals, single exit.
        Low = early returns, guard clauses.
        """
        if not functions:
            return 0.5

        total = len(functions)
        nested_ratio = sum(1 for f in functions if f.uses_nested_conditionals) / total
        early_return_ratio = sum(1 for f in functions if f.uses_early_return) / total
        avg_nesting = sum(f.nesting_depth for f in functions) / total
        avg_returns = sum(f.num_return_statements for f in functions) / total

        # High score = nested, single exit
        # Low score = early returns
        score = (
            0.3 * nested_ratio
            + 0.3 * _sigmoid(avg_nesting, midpoint=2.5, steepness=1.5)
            + 0.2 * (1.0 - early_return_ratio)
            + 0.2 * _sigmoid(1.0 / max(avg_returns, 0.1), midpoint=0.5, steepness=1.0)
        )
        return _clamp(score)

    def _score_data_structure(
        self,
        classes: List[ClassFeatures],
        num_enums: int,
        num_dataclasses: int,
        num_type_aliases: int,
        num_functions: int,
    ) -> float:
        """Data Structure Choice: desire for explicitness.

        High = custom types, enums, dataclasses.
        Low = primitives and maps everywhere.
        """
        if not classes and num_enums == 0 and num_dataclasses == 0:
            return 0.15

        total_custom_types = len(classes) + num_enums + num_dataclasses + num_type_aliases
        type_density = total_custom_types / max(num_functions, 1)

        class_with_methods = sum(1 for c in classes if c.num_methods > 0) / max(len(classes), 1)

        score = (
            0.4 * _sigmoid(type_density, midpoint=0.3, steepness=3.0)
            + 0.3 * _sigmoid(num_enums + num_dataclasses, midpoint=2.0, steepness=1.0)
            + 0.3 * class_with_methods
        )
        return _clamp(score)

    def _score_state_management(self, functions: List[FunctionFeatures]) -> float:
        """State Management: time vs. space thinking.

        High = immutable, functional chains.
        Low = mutable, in-place transforms.
        """
        if not functions:
            return 0.5

        total = len(functions)
        avg_mutations = sum(f.num_mutations for f in functions) / total

        # More mutations = lower score (more mutable style)
        # Fewer mutations = higher score (more immutable/functional style)
        score = 1.0 - _sigmoid(avg_mutations, midpoint=1.0, steepness=1.5)
        return _clamp(score)

    def _score_decomposition(self, functions: List[FunctionFeatures], total_lines: int) -> float:
        """Decomposition Pattern: granularity of mental chunks.

        High = many small functions.
        Low = few large functions.
        """
        if not functions:
            return 0.5

        avg_length = sum(f.num_lines for f in functions) / len(functions)
        func_density = len(functions) / max(total_lines / 100.0, 1.0)  # functions per 100 lines

        score = (
            0.5 * (1.0 - _sigmoid(avg_length, midpoint=20.0, steepness=0.15))
            + 0.5 * _sigmoid(func_density, midpoint=3.0, steepness=0.5)
        )
        return _clamp(score)

    def _score_comment_density(
        self,
        functions: List[FunctionFeatures],
        total_lines: int,
        total_comment_lines: int,
    ) -> float:
        """Comment Density: internal vs. external documentation preference.

        High = frequent, explanatory comments.
        Low = sparse or absent.
        """
        if total_lines == 0:
            return 0.5

        overall_ratio = total_comment_lines / total_lines

        # Also check function-level ratios
        if functions:
            avg_func_comment_ratio = sum(f.comment_to_code_ratio for f in functions) / len(functions)
        else:
            avg_func_comment_ratio = overall_ratio

        score = (
            0.5 * _sigmoid(overall_ratio, midpoint=0.15, steepness=10.0)
            + 0.5 * _sigmoid(avg_func_comment_ratio, midpoint=0.15, steepness=8.0)
        )
        return _clamp(score)
