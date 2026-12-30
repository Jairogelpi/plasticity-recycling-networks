"""
Knowledge Registry (K_t): Stores standalone certified SymbolicPrograms,
their contracts, formal verification certificates, and exact byte counts.
"""

from __future__ import annotations

from dataclasses import dataclass

from architecture.compiler.compiler import SymbolicProgram
from architecture.verifier.formal_verifier import VerificationCertificate


@dataclass(frozen=True)
class RegistryEntry:
    program: SymbolicProgram
    certificate: VerificationCertificate
    version: int = 1


class KnowledgeRegistry:
    """Immutable append-only store of certified algorithmic capabilities K_t."""

    def __init__(self) -> None:
        self._entries_by_task: dict[int, RegistryEntry] = {}
        self._programs_by_id: dict[str, SymbolicProgram] = {}

    def register(
        self,
        program: SymbolicProgram,
        cert: VerificationCertificate,
        allow_empirical_composition: bool = False,
    ) -> None:
        is_formal = cert.status == "ACCEPTED" and cert.non_interference_verified
        is_emp_comp = (
            allow_empirical_composition
            and program.kind == "composite"
            and cert.status == "EMPIRICAL_ONLY"
            and cert.non_interference_verified
        )
        if not (is_formal or is_emp_comp):
            raise ValueError(f"Refusing to register uncertified program {program.program_id}: {cert.status}")
        entry = RegistryEntry(program=program, certificate=cert, version=1)
        self._entries_by_task[program.task_id] = entry
        self._programs_by_id[program.program_id] = program

    def certified_count(self) -> int:
        return sum(1 for e in self._entries_by_task.values() if e.certificate.status == "ACCEPTED")

    def has_task(self, task_id: int) -> bool:
        return task_id in self._entries_by_task

    def get_entry(self, task_id: int) -> RegistryEntry:
        return self._entries_by_task[task_id]

    def all_programs(self) -> dict[str, SymbolicProgram]:
        return dict(self._programs_by_id)

    def task_ids(self) -> list[int]:
        return sorted(self._entries_by_task.keys())

    def count(self) -> int:
        return len(self._entries_by_task)

    def total_bytes(self) -> int:
        return sum(e.program.serialized_bytes() for e in self._entries_by_task.values())
