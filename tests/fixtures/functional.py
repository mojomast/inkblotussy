"""Functional style code - pure functions, no mutation, type annotations."""

from typing import Optional


def add(a: int, b: int) -> int:
    return a + b


def multiply(a: int, b: int) -> int:
    return a * b


def compose(f, g):
    """Compose two functions: compose(f, g)(x) == f(g(x))"""
    return lambda x: f(g(x))


def filter_even(numbers: list[int]) -> list[int]:
    return [n for n in numbers if n % 2 == 0]


def map_double(numbers: list[int]) -> list[int]:
    return [n * 2 for n in numbers]


def reduce_sum(numbers: list[int]) -> int:
    total = 0
    for n in numbers:
        total += n
    return total


def maybe_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except ValueError:
        return None


def pipe(data, *functions):
    """Pipe data through a series of functions."""
    result = data
    for func in functions:
        result = func(result)
    return result
