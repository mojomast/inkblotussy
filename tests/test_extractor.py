"""Tests for inkblot AST feature extraction."""

import os
import tempfile
import pytest

from inkblot.extractor import FeatureExtractor
from inkblot.models import FileFeatures, FunctionFeatures, ClassFeatures


FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


class TestFeatureExtractorFile:
    def setup_method(self):
        self.extractor = FeatureExtractor()

    def test_extract_simple_function(self):
        source = "def hello():\n    return 42\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert isinstance(result, FileFeatures)
        assert len(result.functions) == 1
        assert result.functions[0].name == "hello"
        assert result.functions[0].num_return_statements == 1

    def test_extract_class(self):
        source = "class Foo:\n    def bar(self):\n        pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert len(result.classes) == 1
        assert result.classes[0].name == "Foo"
        assert result.classes[0].num_methods == 1

    def test_extract_nonexistent_file(self):
        result = self.extractor.extract_file("/nonexistent/path.py")
        assert result.file_path == "/nonexistent/path.py"
        assert result.functions == []

    def test_extract_syntax_error(self):
        source = "def broken(\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert result.total_lines > 0
        assert result.functions == []  # Can't parse

    def test_extract_imports(self):
        source = "import os\nimport sys\nfrom pathlib import Path\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert result.import_count == 3

    def test_extract_try_except(self):
        source = "def safe():\n    try:\n        x = 1\n    except ValueError:\n        pass\n    except KeyError:\n        pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        func = result.functions[0]
        assert func.has_try_except is True
        assert func.num_catch_blocks == 2

    def test_extract_comments(self):
        source = "# top comment\ndef f():\n    # inline comment\n    pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert result.comment_lines >= 2

    def test_extract_dataclass(self):
        source = "from dataclasses import dataclass\n\n@dataclass\nclass Point:\n    x: int = 0\n    y: int = 0\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert result.num_dataclasses == 1

    def test_extract_enum(self):
        source = "from enum import Enum\n\nclass Color(Enum):\n    RED = 1\n    BLUE = 2\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert result.num_enums == 1

    def test_extract_inheritance(self):
        source = "class Base:\n    pass\n\nclass Child(Base):\n    pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        child = [c for c in result.classes if c.name == "Child"][0]
        assert child.inheritance_depth == 1

    def test_extract_early_return(self):
        source = "def guard(x):\n    if x is None:\n        return 0\n    result = x * 2\n    result += 1\n    result *= 3\n    return result\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        func = result.functions[0]
        assert func.uses_early_return is True
        assert func.num_return_statements == 2

    def test_extract_nesting_depth(self):
        source = "def deep():\n    if True:\n        if True:\n            for i in range(10):\n                pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        func = result.functions[0]
        assert func.nesting_depth >= 3
        assert func.uses_nested_conditionals is True

    def test_extract_assertions(self):
        source = "def tested():\n    assert True\n    assert 1 == 1\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        assert result.functions[0].num_assertions == 2

    def test_extract_abstract_class(self):
        source = "from abc import ABC, abstractmethod\n\nclass Base(ABC):\n    @abstractmethod\n    def do_it(self):\n        pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        cls = result.classes[0]
        assert cls.is_abstract is True

    def test_extract_generic_types(self):
        source = "from typing import Generic, TypeVar\nT = TypeVar('T')\nclass Box(Generic[T]):\n    pass\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(source)
            f.flush()
            result = self.extractor.extract_file(f.name)
        os.unlink(f.name)
        cls = result.classes[0]
        assert cls.uses_generic_types is True


class TestFeatureExtractorDirectory:
    def setup_method(self):
        self.extractor = FeatureExtractor()

    def test_extract_directory(self):
        results = self.extractor.extract_directory(FIXTURES_DIR)
        assert len(results) >= 3  # At least minimalist, maximalist, functional, imperative

    def test_extract_minimalist_fixture(self):
        path = os.path.join(FIXTURES_DIR, "minimalist.py")
        result = self.extractor.extract_file(path)
        assert result.total_lines > 0
        # Minimalist code should have low comment density
        # and simple structures

    def test_extract_maximalist_fixture(self):
        path = os.path.join(FIXTURES_DIR, "maximalist.py")
        result = self.extractor.extract_file(path)
        assert result.total_lines > 0
        # Maximalist code should have classes, error handling, etc.


class TestFeatureExtractorSource:
    def setup_method(self):
        self.extractor = FeatureExtractor()

    def test_extract_from_source_string(self):
        source = "def hello():\n    return 'world'\n"
        result = self.extractor._extract_from_source(source, "<test>")
        assert result.file_path == "<test>"
        assert len(result.functions) == 1

    def test_empty_source(self):
        result = self.extractor._extract_from_source("", "<empty>")
        assert result.total_lines == 1  # empty string = 1 line
        assert result.functions == []

    def test_variable_name_lengths(self):
        source = "def f():\n    x = 1\n    very_long_variable_name = 2\n"
        result = self.extractor._extract_from_source(source, "<test>")
        func = result.functions[0]
        assert 1 in func.variable_name_lengths  # x
        assert 23 in func.variable_name_lengths  # very_long_variable_name

    def test_cyclomatic_complexity(self):
        source = "def complex(x, y):\n    if x > 0:\n        pass\n    elif y > 0:\n        pass\n    else:\n        pass\n"
        result = self.extractor._extract_from_source(source, "<test>")
        func = result.functions[0]
        assert func.cyclomatic_complexity >= 3  # if + elif + else

    def test_type_alias_detection(self):
        source = "ResultType = str\nConfigAlias = dict\n"
        result = self.extractor._extract_from_source(source, "<test>")
        assert result.num_type_aliases == 2
