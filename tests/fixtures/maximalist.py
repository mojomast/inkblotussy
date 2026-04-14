"""Maximalist code style - deeply abstracted, heavily documented, defensive."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Optional, List
from dataclasses import dataclass
from enum import Enum


class ProcessingMode(Enum):
    """Enum for processing modes."""
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    BATCH = "batch"


T = TypeVar("T")
ResultType = Optional[str]


@dataclass
class ProcessingResult:
    """Data class for processing results."""
    value: str = ""
    success: bool = True
    error_message: Optional[str] = None


class BaseProcessor(ABC, Generic[T]):
    """Abstract base class for all processors with generic type support."""

    @abstractmethod
    def process(self, input_data: T) -> ProcessingResult:
        """Process the input data and return a result.

        Args:
            input_data: The data to process, typed as T.

        Returns:
            A ProcessingResult containing the output.

        Raises:
            ValueError: If the input is invalid.
        """
        ...

    @abstractmethod
    def validate(self, input_data: T) -> bool:
        """Validate the input data before processing."""
        ...


class SequentialProcessor(BaseProcessor[str]):
    """A sequential processor that processes data in order."""

    def __init__(self, max_retries: int = 3, timeout: float = 30.0) -> None:
        """Initialize the processor with retry and timeout settings."""
        self._max_retries = max_retries
        self._timeout = timeout
        self._results: List[ProcessingResult] = []

    def process(self, input_data: str) -> ProcessingResult:
        """Process input data sequentially with error handling.

        This method attempts to process the input data, retrying on failure
        up to max_retries times. Each attempt has a timeout.

        Args:
            input_data: The string data to process.

        Returns:
            ProcessingResult with success status and value or error.
        """
        if not self.validate(input_data):
            return ProcessingResult(
                value="",
                success=False,
                error_message="Validation failed"
            )

        for attempt in range(self._max_retries):
            try:
                assert len(input_data) > 0, "Input must not be empty"
                processed_value = self._transform(input_data)
                result = ProcessingResult(value=processed_value, success=True)
                self._results.append(result)
                return result
            except ValueError as exc:
                if attempt == self._max_retries - 1:
                    return ProcessingResult(
                        value="",
                        success=False,
                        error_message=f"Value error after {attempt + 1} attempts: {exc}"
                    )
            except TypeError as exc:
                return ProcessingResult(
                    value="",
                    success=False,
                    error_message=f"Type error: {exc}"
                )
            except Exception as exc:
                return ProcessingResult(
                    value="",
                    success=False,
                    error_message=f"Unexpected error: {exc}"
                )

        return ProcessingResult(value="", success=False, error_message="Max retries exceeded")

    def validate(self, input_data: str) -> bool:
        """Validate input data meets requirements."""
        try:
            assert input_data is not None, "Input cannot be None"
            return isinstance(input_data, str) and len(input_data.strip()) > 0
        except (AttributeError, TypeError):
            return False

    def _transform(self, data: str) -> str:
        """Internal transformation method."""
        return data.strip().upper()


class ParallelProcessor(BaseProcessor[List[str]]):
    """A parallel processor for batch data."""

    def process(self, input_data: List[str]) -> ProcessingResult:
        """Process a list of strings in parallel."""
        if not input_data:
            return ProcessingResult(
                value="",
                success=False,
                error_message="Empty input list"
            )
        try:
            results = [self._transform(item) for item in input_data]
            return ProcessingResult(value=", ".join(results), success=True)
        except Exception as exc:
            return ProcessingResult(
                value="",
                success=False,
                error_message=str(exc)
            )

    def validate(self, input_data: List[str]) -> bool:
        """Validate the input list."""
        return isinstance(input_data, list) and len(input_data) > 0

    def _transform(self, data: str) -> str:
        """Transform a single item."""
        return data.strip().lower()
