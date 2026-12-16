"""Built-in problem plugins and resolver helpers for the Rocq-verified SpaDA compiler."""
from __future__ import annotations

from ..job import CompiledJob
from .matmul import (
    DEFAULT_TILE,
    GRID,
    Shape,
    describe_matmul,
    manual_proof_fixture as _matmul_manual_proof_fixture,
    matmul_abi,
    matmul_job,
    matmul_proof_spec,
    parse_tile,
)

BUILTIN_JOBS: tuple[str, ...] = ("matmul",)

__all__ = [
    "BUILTIN_JOBS",
    "DEFAULT_TILE",
    "GRID",
    "Shape",
    "describe_job",
    "manual_proof_fixture",
    "matmul_abi",
    "matmul_job",
    "matmul_proof_spec",
    "parse_tile",
    "resolve_builtin",
]


def resolve_builtin(name: str, *, tile: Shape | None = None) -> CompiledJob:
    """Resolve a named built-in job plugin into a ``CompiledJob``."""
    if name == "matmul":
        return matmul_job(DEFAULT_TILE if tile is None else tile)
    raise ValueError(f"unknown built-in job {name!r} (available: {', '.join(BUILTIN_JOBS)})")


def describe_job(job: CompiledJob) -> str:
    """Human-readable one-line description of ``job`` for CLI reports."""
    if job.name == "matmul":
        return describe_matmul(job)
    return job.describe()


def manual_proof_fixture(job: CompiledJob) -> str | None:
    """Controller-side hand proof fixture for a built-in job's controls, if any."""
    if job.name == "matmul":
        return _matmul_manual_proof_fixture(job)
    return None
