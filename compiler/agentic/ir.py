"""Trusted handling of candidate kernels given as ``Spada.export`` JSON.

``reify`` turns the parsed JSON into a closed Gallina term built only from
fully qualified ``SpatialCSL.SpadaIR.Spada`` constructors, list/option/pair/
bool constructors and scoped string/Z/nat literals; no model-written text
reaches Rocq. It needs only ``PRELUDE`` (literal notations) in scope and has
type ``KERNEL_TYPE``.

``validate`` checks the supported static subset and the matmul ABI, then
returns the ``SpadaDataflow.run_phased`` order: one entry per (PE, phase in
which that PE has a Compute block), derived from the candidate's own
communication. Its acceptance is a precondition for proof, not a proof.
The inputs ``a`` and ``b`` are ordinary device memory: a program may
overwrite them, and only ``c`` is observed.
"""
from __future__ import annotations

from typing import Any

from .ir_check import PES, check
from .ir_syntax import KERNEL_TYPE, PRELUDE, IRError, decode, export, gallina

__all__ = ["IRError", "KERNEL_TYPE", "PES", "PRELUDE", "canonical_json", "reify", "validate"]


def reify(ir: Any) -> str:
    """Closed Gallina ``Spada.kernel`` term for a parsed ``Spada.export`` value."""
    return gallina(decode(ir))


def validate(ir: Any, shape: tuple[int, int, int]) -> list[tuple[int, int]]:
    """Validate for local tiles ``shape = (mt, kt, nt)``; return the run_phased PE order."""
    return check(decode(ir), shape)


def canonical_json(ir: Any) -> str:
    """The exact ``Spada.export`` string of the reified term, for hashing and dedup."""
    return export(decode(ir))
