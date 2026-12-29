"""
Plasticity Recycler (INV-05, INV-06, INV-07):
Atomically commits a certified program to K_t and R_t, then PHYSICALLY WIPES
and freshly reinitializes the retired PlasticSlot weights so its full learning
capacity is restored for future tasks.
"""

from __future__ import annotations

from dataclasses import dataclass

from architecture.compiler.compiler import SymbolicProgram
from architecture.economic_controller.controller import EconomicDecision
from architecture.knowledge_registry.registry import KnowledgeRegistry
from architecture.plastic_core.core import PlasticSlot
from architecture.router.router import KnowledgeRouter
from architecture.verifier.formal_verifier import VerificationCertificate


@dataclass(frozen=True)
class RecycleEvent:
    task_id: int
    slot_id: int
    program_id: str
    recycled: bool
    freed_slot_bytes: int
    added_program_bytes: int
    net_byte_dividend: int
    reason: str


class PlasticityRecycler:
    """Safely retires and reinitializes certified active slots."""

    def __init__(self, registry: KnowledgeRegistry, router: KnowledgeRouter) -> None:
        self.registry = registry
        self.router = router
        self.events: list[RecycleEvent] = []

    def consolidate_and_recycle(
        self,
        slot: PlasticSlot,
        program: SymbolicProgram,
        cert: VerificationCertificate,
        decision: EconomicDecision,
    ) -> RecycleEvent:
        if not decision.approve or cert.status != "ACCEPTED" or not cert.non_interference_verified:
            ev = RecycleEvent(
                task_id=program.task_id,
                slot_id=slot.slot_id,
                program_id=program.program_id,
                recycled=False,
                freed_slot_bytes=0,
                added_program_bytes=0,
                net_byte_dividend=0,
                reason=f"Retained in PlasticCore: {decision.reason}",
            )
            self.events.append(ev)
            return ev

        # Step 1: Atomically register certified standalone program and switch router
        self.registry.register(program, cert)
        self.router.promote_to_symbolic(program.task_id)

        # Step 2: Physically wipe & freshly Kaiming-reinitialize the retired active slot!
        freed_bytes = slot.storage_bytes()
        slot.reinitialize()
        slot.recycle_count += 1

        ev = RecycleEvent(
            task_id=program.task_id,
            slot_id=slot.slot_id,
            program_id=program.program_id,
            recycled=True,
            freed_slot_bytes=freed_bytes,
            added_program_bytes=program.serialized_bytes(),
            net_byte_dividend=freed_bytes - program.serialized_bytes() - KnowledgeRouter.BYTES_PER_ROUTE_ENTRY,
            reason=decision.reason,
        )
        self.events.append(ev)
        return ev
