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

    def register(self, program: SymbolicProgram, cert: VerificationCertificate) -> None:
        if cert.status != "ACCEPTED" or not cert.non_interference_verified:
            raise ValueError(f"Refusing to register uncertified program {program.program_id}: {cert.status}")
        entry = RegistryEntry(program=program, certificate=cert, version=1)
        self._entries_by_task[program.task_id] = entry
        self._programs_by_id[program.program_id] = program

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
