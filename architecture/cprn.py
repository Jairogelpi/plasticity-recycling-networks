"""
Integrated Certified Plasticity-Recycling Network (CPRN — INV-11 & INV-13).

Wires all 10 architectural components:
PlasticCore, MechanismDiscovery, InterfaceLearner, KnowledgeCompiler,
FormalVerifier, KnowledgeRegistry, KnowledgeRouter, PlasticityRecycler,
CompositionalLearner, and EconomicController.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np

from architecture.compiler.compiler import KnowledgeCompiler, SymbolicProgram
from architecture.compositional_learner.composer import CompositionalLearner
from architecture.economic_controller.controller import EconomicController
from architecture.knowledge_registry.registry import KnowledgeRegistry
from architecture.mechanism_discovery.discovery import MechanismDiscovery
from architecture.plastic_core.core import ConsolidationRegConfig, PlasticCore
from architecture.plasticity_recycler.recycler import PlasticityRecycler, RecycleEvent
from architecture.router.router import KnowledgeRouter
from architecture.verifier.formal_verifier import FormalVerifier, VerificationCertificate


@dataclass(frozen=True)
class TaskLearningRecord:
    task_id: int
    mode: str  # "composed" | "consolidated_recycled" | "retained_neural" | "capacity_exhausted"
    train_steps: int
    cert_status: str
    cert_method: str
    cert_upper_bound: float | None
    program_bytes: int
    recycled_slot_bytes: int
    free_slots_after: int
    elapsed_seconds: float


class CPRN:
    """
    Full closed-loop Certified Plasticity-Recycling Network:
        M_t = (N_{theta_t}, K_t, R_t)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim_per_slot: int = 12,
        n_slots: int = 4,
        eps_cert: float = 0.08,
        reg_config: ConsolidationRegConfig | None = None,
        min_compression_ratio: float = 1.05,
        enable_composition: bool = True,
        enable_recycling: bool = True,
        use_z3_verifier: bool = True,
        force_z3_every_n: int = 5,
        seed: int = 42,
    ) -> None:
        self.in_dim = in_dim
        self.eps_cert = eps_cert
        self.reg_config = reg_config if reg_config is not None else ConsolidationRegConfig()
        self.enable_composition = enable_composition
        self.enable_recycling = enable_recycling
        self.use_z3_verifier = use_z3_verifier
        self.force_z3_every_n = force_z3_every_n

        self.core = PlasticCore(in_dim=in_dim, hidden_dim_per_slot=hidden_dim_per_slot, n_slots=n_slots, seed=seed)
        self.discovery = MechanismDiscovery()
        self.compiler = KnowledgeCompiler()
        self.verifier = FormalVerifier()
        self.registry = KnowledgeRegistry()
        self.router = KnowledgeRouter(self.core, self.registry)
        self.economic = EconomicController(min_compression_ratio=min_compression_ratio)
        self.recycler = PlasticityRecycler(self.registry, self.router)
        self.composer = CompositionalLearner(max_callees=3, r2_threshold=0.96)

        self.history: list[TaskLearningRecord] = []
        self.total_train_steps: int = 0
        self.total_verification_seconds: float = 0.0

    def learn_task(
        self,
        task_id: int,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 240,
        lr: float = 0.025,
        domain_low: float = -1.0,
        domain_high: float = 1.0,
    ) -> TaskLearningRecord:
        t0 = time.perf_counter()

        # 1. Try Compositional Learner first (INV-08): reuse certified programs in K_t
        if self.enable_composition and self.registry.count() > 0:
            composed = self.composer.try_compose(
                task_id=task_id,
                x_train=x_train,
                y_train=y_train,
                registry=self.registry,
                domain_low=domain_low,
                domain_high=domain_high,
            )
            if composed is not None:
                comp_prog, comp_cert = composed
                self.registry.register(comp_prog, comp_cert, allow_empirical_composition=True)
                self.router.promote_to_symbolic(task_id)
                rec = TaskLearningRecord(
                    task_id=task_id,
                    mode="composed",
                    train_steps=0,
                    cert_status=comp_cert.status,
                    cert_method=comp_cert.method,
                    cert_upper_bound=comp_cert.certified_upper_bound,
                    program_bytes=comp_prog.serialized_bytes(),
                    recycled_slot_bytes=0,
                    free_slots_after=len(self.core.free_slots()),
                    elapsed_seconds=round(time.perf_counter() - t0, 4),
                )
                self.history.append(rec)
                return rec

        # 2. Allocate a free isolated slot in PlasticCore
        slot = self.core.allocate_slot(task_id)
        if slot is None:
            rec = TaskLearningRecord(
                task_id=task_id,
                mode="capacity_exhausted",
                train_steps=0,
                cert_status="NONE",
                cert_method="none",
                cert_upper_bound=None,
                program_bytes=0,
                recycled_slot_bytes=0,
                free_slots_after=0,
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )
            self.history.append(rec)
            return rec

        self.router.bind_neural_task(task_id, slot.slot_id)

        # 3. Train plastic slot (with consolidation-oriented regularization, INV-10)
        train_info = self.core.train_slot(slot, x_train, y_train, epochs=epochs, lr=lr, reg=self.reg_config)
        self.total_train_steps += train_info["steps"]

        if not self.enable_recycling:
            rec = TaskLearningRecord(
                task_id=task_id,
                mode="retained_neural",
                train_steps=train_info["steps"],
                cert_status="SKIPPED",
                cert_method="recycling_disabled",
                cert_upper_bound=None,
                program_bytes=0,
                recycled_slot_bytes=0,
                free_slots_after=len(self.core.free_slots()),
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )
            self.history.append(rec)
            return rec

        # 4. Mechanism Discovery -> Knowledge Compilation -> Formal Verification -> Economic Decision -> Recycle
        mech = self.discovery.discover(slot, eps_budget=self.eps_cert, domain_low=domain_low, domain_high=domain_high)
        prog = self.compiler.compile_slot(slot, mech, task_id=task_id, domain_low=domain_low, domain_high=domain_high)
        force_z3 = self.use_z3_verifier and (self.force_z3_every_n > 0) and (task_id % self.force_z3_every_n == 0)

        cert = self.verifier.verify(
            core=self.core,
            slot=slot,
            program=prog,
            eps=self.eps_cert,
            router_slot_bindings=self.router.neural_slot_bindings,
            use_z3_if_needed=self.use_z3_verifier,
            force_z3=force_z3,
            z3_timeout_ms=4000,
        )
        self.total_verification_seconds += cert.elapsed_seconds

        decision = self.economic.evaluate(slot, prog, cert, expected_reuse_factor=1.0)
        ev = self.recycler.consolidate_and_recycle(slot, prog, cert, decision)

        rec = TaskLearningRecord(
            task_id=task_id,
            mode="consolidated_recycled" if ev.recycled else "retained_neural",
            train_steps=train_info["steps"],
            cert_status=cert.status,
            cert_method=cert.method,
            cert_upper_bound=cert.certified_upper_bound,
            program_bytes=ev.added_program_bytes,
            recycled_slot_bytes=ev.freed_slot_bytes,
            free_slots_after=len(self.core.free_slots()),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )
        self.history.append(rec)
        return rec

    def predict(self, task_id: int, x: np.ndarray, require_in_domain: bool = False) -> np.ndarray:
        return self.router.predict(task_id, x, require_in_domain=require_in_domain)

    def storage_breakdown_bytes(self) -> dict[str, int]:
        net_b = self.core.total_bytes()
        lib_b = self.registry.total_bytes()
        route_b = self.router.total_bytes()
        return {
            "plastic_core_bytes": net_b,
            "knowledge_registry_bytes": lib_b,
            "router_bytes": route_b,
            "total_bytes": net_b + lib_b + route_b,
        }
