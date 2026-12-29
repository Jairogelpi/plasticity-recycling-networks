"""
Economic Controller: Enforces Theorem 1 & Theorem 2 (INV-01.01) before allowing
any consolidation and weight retirement. Rejects non-compressive consolidations
so the architecture honestly keeps non-consolidable tasks in PlasticCore.
"""

from __future__ import annotations

from dataclasses import dataclass

from architecture.compiler.compiler import SymbolicProgram
from architecture.plastic_core.core import PlasticSlot
from architecture.router.router import KnowledgeRouter
from architecture.verifier.formal_verifier import VerificationCertificate


@dataclass(frozen=True)
class EconomicDecision:
    approve: bool
    slot_bytes: int
    program_effective_bytes: int
    byte_dividend: int
    compression_ratio: float
    reason: str


class EconomicController:
    """Decides whether a certified consolidation yields a strict positive resource dividend."""

    def __init__(self, min_compression_ratio: float = 1.05) -> None:
        self.min_compression_ratio = min_compression_ratio

    def evaluate(
        self,
        slot: PlasticSlot,
        program: SymbolicProgram,
        cert: VerificationCertificate,
        expected_reuse_factor: float = 1.0,
    ) -> EconomicDecision:
        slot_b = slot.storage_bytes()
        prog_b = program.serialized_bytes()
        eff_b = int(round(prog_b / max(1.0, expected_reuse_factor))) + KnowledgeRouter.BYTES_PER_ROUTE_ENTRY
        dividend = slot_b - eff_b
        ratio = slot_b / max(1, eff_b)

        if cert.status != "ACCEPTED" or not cert.non_interference_verified:
            return EconomicDecision(
                approve=False,
                slot_bytes=slot_b,
                program_effective_bytes=eff_b,
                byte_dividend=dividend,
                compression_ratio=round(ratio, 3),
                reason=f"Verification failed ({cert.status}): {cert.reason}",
            )

        if ratio < self.min_compression_ratio or dividend <= 0:
            return EconomicDecision(
                approve=False,
                slot_bytes=slot_b,
                program_effective_bytes=eff_b,
                byte_dividend=dividend,
                compression_ratio=round(ratio, 3),
                reason=f"No net byte dividend (slot={slot_b}B, eff={eff_b}B, ratio={ratio:.2f}x < {self.min_compression_ratio}x).",
            )

        return EconomicDecision(
            approve=True,
            slot_bytes=slot_b,
            program_effective_bytes=eff_b,
            byte_dividend=dividend,
            compression_ratio=round(ratio, 3),
            reason=f"Approved: net dividend +{dividend}B ({ratio:.2f}x compression).",
        )
