"""Evaluation: metrics, benchmarking, and multi-model comparison."""

from evaluation.evaluator import Evaluator
from evaluation.benchmarker import benchmark_inference
from evaluation.comparator import ModelComparator

__all__ = [
    "Evaluator",
    "benchmark_inference",
    "ModelComparator",
]
