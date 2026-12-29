"""
Knowledge Router (R_t): Selects between certified symbolic execution in K_t
and neural slot execution in PlasticCore N_{theta_t}, enforcing domain contracts D.
"""

from __future__ import annotations

import numpy as np

from architecture.knowledge_registry.registry import KnowledgeRegistry
from architecture.plastic_core.core import PlasticCore


class KnowledgeRouter:
    """Routes task evaluations with exact byte accounting (8 bytes per routing entry)."""

    BYTES_PER_ROUTE_ENTRY = 8  # task_id (2B) + target_type (1B) + ptr/slot (2B) + flags/pad (3B)

    def __init__(self, core: PlasticCore, registry: KnowledgeRegistry) -> None:
        self.core = core
        self.registry = registry
        self.neural_slot_bindings: dict[int, int] = {}  # task_id -> slot_id (unconsolidated)
        self.symbolic_tasks: set[int] = set()
        self.symbolic_calls: int = 0
        self.neural_calls: int = 0

    def bind_neural_task(self, task_id: int, slot_id: int) -> None:
        self.neural_slot_bindings[task_id] = slot_id

    def promote_to_symbolic(self, task_id: int) -> None:
        if not self.registry.has_task(task_id):
            raise ValueError(f"Task {task_id} is not certified in KnowledgeRegistry")
        self.neural_slot_bindings.pop(task_id, None)
        self.symbolic_tasks.add(task_id)

    def is_in_domain(self, task_id: int, x: np.ndarray) -> bool:
        entry = self.registry.get_entry(task_id)
        lo = entry.program.interface.domain_low
        hi = entry.program.interface.domain_high
        return bool(np.all(x >= lo - 1e-6) and np.all(x <= hi + 1e-6))

    def predict(self, task_id: int, x: np.ndarray, require_in_domain: bool = False) -> np.ndarray:
        if task_id in self.symbolic_tasks:
            entry = self.registry.get_entry(task_id)
            if require_in_domain and not self.is_in_domain(task_id, x):
                raise ValueError(f"Input out of certified domain D for task {task_id}")
            self.symbolic_calls += 1
            return entry.program.execute(x, registry_lookup=self.registry.all_programs())

        if task_id in self.neural_slot_bindings:
            slot = self.core.slots[self.neural_slot_bindings[task_id]]
            self.neural_calls += 1
            return slot.predict(x)

        raise KeyError(f"Unknown task_id {task_id} in KnowledgeRouter")

    def total_bytes(self) -> int:
        n_routes = len(self.neural_slot_bindings) + len(self.symbolic_tasks)
        return n_routes * self.BYTES_PER_ROUTE_ENTRY
