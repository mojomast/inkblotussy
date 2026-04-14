"""AST-based feature extraction for Python source code."""

from __future__ import annotations

import ast
import os
import tokenize
import io
from typing import List, Optional

from .models import FunctionFeatures, ClassFeatures, FileFeatures


class FeatureExtractor:
    """Extract cognitive features from Python source files using AST analysis."""

    def extract_file(self, file_path: str) -> FileFeatures:
        """Extract features from a single Python file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                source = f.read()
        except (OSError, IOError):
            return FileFeatures(file_path=file_path)

        return self._extract_from_source(source, file_path)

    def _extract_from_source(self, source: str, file_path: str = "<string>") -> FileFeatures:
        """Extract features from source code string."""
        total_lines = source.count("\n") + 1
        comment_lines = self._count_comment_lines(source)

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return FileFeatures(
                file_path=file_path,
                total_lines=total_lines,
                comment_lines=comment_lines,
            )

        functions: List[FunctionFeatures] = []
        classes: List[ClassFeatures] = []

        import_count = 0
        num_enums = 0
        num_dataclasses = 0
        num_type_aliases = 0
        num_interfaces = 0

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                import_count += 1
            elif isinstance(node, ast.ClassDef):
                cls_feat = self._extract_class(node, file_path, source)
                classes.append(cls_feat)
                # Check for enum
                for base in node.bases:
                    base_name = self._get_name(base)
                    if base_name and "Enum" in base_name:
                        num_enums += 1
                    if base_name and base_name == "ABC":
                        num_interfaces += 1
                # Check for dataclass decorator
                for dec in node.decorator_list:
                    dec_name = self._get_name(dec)
                    if dec_name == "dataclass":
                        num_dataclasses += 1
            elif isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                # Only top-level functions (class methods handled separately)
                if not self._is_method(tree, node):
                    func_feat = self._extract_function(node, file_path, source)
                    functions.append(func_feat)
            elif isinstance(node, ast.Assign):
                # TypeAlias detection (simple heuristic)
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.endswith(("Type", "Alias")):
                        num_type_aliases += 1

        return FileFeatures(
            file_path=file_path,
            functions=functions,
            classes=classes,
            total_lines=total_lines,
            comment_lines=comment_lines,
            import_count=import_count,
            num_enums=num_enums,
            num_dataclasses=num_dataclasses,
            num_type_aliases=num_type_aliases,
            num_interfaces=num_interfaces,
        )

    def extract_directory(self, dir_path: str) -> List[FileFeatures]:
        """Extract features from all Python files in a directory recursively."""
        results: List[FileFeatures] = []
        for root, _dirs, files in os.walk(dir_path):
            for fname in files:
                if fname.endswith(".py"):
                    fpath = os.path.join(root, fname)
                    results.append(self.extract_file(fpath))
        return results

    def _is_method(self, tree: ast.AST, func_node: ast.FunctionDef) -> bool:
        """Check if a function node is actually a method inside a class."""
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if item is func_node:
                        return True
        return False

    def _extract_function(
        self, node: ast.FunctionDef, file_path: str, source: str
    ) -> FunctionFeatures:
        """Extract features from a function/method AST node."""
        lines = source.splitlines()
        line_start = node.lineno
        line_end = getattr(node, "end_lineno", line_start) or line_start
        num_lines = max(line_end - line_start + 1, 1)

        # Count returns
        num_returns = 0
        uses_early_return = False
        uses_nested_conditionals = False
        nesting_depth = 0
        num_catch_blocks = 0
        has_try_except = False
        num_assertions = 0
        num_optional_types = 0
        num_mutations = 0
        cyclomatic_complexity = 1

        variable_names: List[str] = []
        first_return_line = None

        for child in ast.walk(node):
            if isinstance(child, ast.Return):
                num_returns += 1
                ret_line = child.lineno
                if first_return_line is None:
                    first_return_line = ret_line
                elif not uses_early_return:
                    # Early return = return before the end of function
                    if ret_line < line_end - 1:
                        uses_early_return = True

            elif isinstance(child, ast.Try):
                has_try_except = True
                num_catch_blocks += len(child.handlers)

            elif isinstance(child, ast.Assert):
                num_assertions += 1

            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                variable_names.append(child.id)

            elif isinstance(child, ast.Subscript):
                # AugAssign or assignment to subscript = mutation
                if isinstance(child.ctx, ast.Store):
                    num_mutations += 1

            elif isinstance(child, ast.AugAssign):
                if isinstance(child.target, ast.Subscript):
                    num_mutations += 1

            elif isinstance(child, ast.AnnAssign):
                # Check for Optional type
                ann = child.annotation
                if self._is_optional_type(ann):
                    num_optional_types += 1

            elif isinstance(child, (ast.If, ast.For, ast.While)):
                cyclomatic_complexity += 1

            elif isinstance(child, ast.BoolOp):
                cyclomatic_complexity += len(child.values) - 1

        # Compute nesting depth
        nesting_depth = self._compute_nesting(node)

        # Check for nested conditionals
        uses_nested_conditionals = nesting_depth > 2

        # Determine early return
        if num_returns > 1 and first_return_line is not None and first_return_line < line_end - 2:
            uses_early_return = True

        # Count comments in function body
        num_comments = 0
        for i in range(line_start - 1, min(line_end, len(lines))):
            stripped = lines[i].strip()
            if stripped.startswith("#"):
                num_comments += 1

        # Variable name lengths
        var_lengths = [len(n) for n in variable_names]

        # Parameters
        num_params = len(node.args.args)
        # Subtract 'self' for methods
        if num_params > 0 and node.args.args[0].arg == "self":
            num_params -= 1

        return FunctionFeatures(
            name=node.name,
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            nesting_depth=nesting_depth,
            num_return_statements=num_returns,
            num_parameters=num_params,
            variable_name_lengths=var_lengths,
            num_comments=num_comments,
            num_lines=num_lines,
            cyclomatic_complexity=cyclomatic_complexity,
            has_try_except=has_try_except,
            num_catch_blocks=num_catch_blocks,
            num_assertions=num_assertions,
            num_optional_types=num_optional_types,
            num_mutations=num_mutations,
            uses_early_return=uses_early_return,
            uses_nested_conditionals=uses_nested_conditionals,
            num_decorators=len(node.decorator_list),
        )

    def _extract_class(
        self, node: ast.ClassDef, file_path: str, source: str
    ) -> ClassFeatures:
        """Extract features from a class AST node."""
        line_start = node.lineno
        line_end = getattr(node, "end_lineno", line_start) or line_start

        # Inheritance depth
        inheritance_depth = len(node.bases)

        # Check if abstract
        is_abstract = False
        for base in node.bases:
            base_name = self._get_name(base)
            if base_name == "ABC":
                is_abstract = True

        # Check for abstract methods
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                for dec in item.decorator_list:
                    dec_name = self._get_name(dec)
                    if dec_name == "abstractmethod":
                        is_abstract = True

        # Check for generic types
        uses_generic_types = False
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Subscript):
                    uses_generic_types = True

        # Extract method features
        method_features: List[FunctionFeatures] = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                feat = self._extract_function(item, file_path, source)
                method_features.append(feat)

        return ClassFeatures(
            name=node.name,
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            inheritance_depth=inheritance_depth,
            num_methods=len(method_features),
            is_abstract=is_abstract,
            method_features=method_features,
            num_decorators=len(node.decorator_list),
            uses_generic_types=uses_generic_types,
        )

    def _compute_nesting(self, node: ast.AST) -> int:
        """Compute maximum nesting depth within a function."""
        max_depth = 0

        def walk(n: ast.AST, depth: int) -> None:
            nonlocal max_depth
            nesting_types = (ast.If, ast.For, ast.While, ast.With, ast.Try)
            for child in ast.iter_child_nodes(n):
                if isinstance(child, nesting_types):
                    new_depth = depth + 1
                    if new_depth > max_depth:
                        max_depth = new_depth
                    walk(child, new_depth)
                else:
                    walk(child, depth)

        walk(node, 0)
        return max_depth

    def _count_comment_lines(self, source: str) -> int:
        """Count comment lines in source code."""
        count = 0
        try:
            tokens = tokenize.generate_tokens(io.StringIO(source).readline)
            for tok_type, _tok_string, _start, _end, _line in tokens:
                if tok_type == tokenize.COMMENT:
                    count += 1
        except tokenize.TokenError:
            # Fallback: count lines starting with #
            for line in source.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    count += 1
        return count

    def _get_name(self, node: ast.AST) -> Optional[str]:
        """Get a string name from an AST node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return node.attr
        elif isinstance(node, ast.Call):
            return self._get_name(node.func)
        elif isinstance(node, ast.Subscript):
            return self._get_name(node.value)
        return None

    def _is_optional_type(self, ann: ast.AST) -> bool:
        """Check if an annotation is Optional[X] or X | None."""
        if isinstance(ann, ast.Subscript):
            # Optional[X]
            if isinstance(ann.value, ast.Name) and ann.value.id == "Optional":
                return True
            # Union[..., None]
            if isinstance(ann.value, ast.Name) and ann.value.id == "Union":
                return True
        if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
            return True
        return False
