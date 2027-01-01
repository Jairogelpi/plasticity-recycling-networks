"""Biblioteca residual sobre una habilidad ya consolidada. Port de theory/lean/CPRN/Online.lean.

Garantía demostrada en Lean para la definición de referencia (este port se contrasta con el binario
de Lean en tests/test_online_library.py, no está demostrado): con ruido acotado por `noise`, los
fallos de toda la vida no superan el número de entradas donde la base falla, sin conocer ese número.
Trabaja con enteros para que Python y Lean calculen exactamente lo mismo.
"""
from __future__ import annotations

import operator
import struct
from typing import Callable

import numpy as np

_HEADER = struct.Struct("<4sqII")  # magia, ruido, posiciones, tareas


def engine_base(engine, task_id: int, keys: np.ndarray, scale: int) -> Callable[[int], int]:
    """Usa como base una habilidad consolidada del motor CPRN-X sobre un catálogo finito de entradas."""
    pred = np.asarray(engine.predict(task_id, keys), dtype=np.float64).reshape(-1)
    if pred.shape[0] != len(keys) or not np.isfinite(pred).all():
        raise ValueError("la habilidad debe dar una salida escalar finita por entrada")
    table = [int(v) for v in np.rint(pred * scale)]
    return table.__getitem__


class OnlineResidualLibrary:
    def __init__(self, base: Callable[[int], int], noise: int) -> None:
        self.base = base
        self.noise = operator.index(noise)
        if self.noise < 0:
            raise ValueError("noise debe ser >= 0")
        self.known: list[int] = []
        self.rows: list[list[int]] = []
        self.labels = 0
        self.mistakes = 0
        self._open: dict[int, int] | None = None

    def start(self, ask: Callable[[int], int]) -> None:
        """Abre una tarea: solo consulta las entradas donde la base ya falló alguna vez."""
        if self._open is not None:
            raise RuntimeError("hay una tarea abierta")
        self._open = {i: operator.index(ask(i)) for i in self.known}
        self.labels += len(self.known)

    def predict(self, i: int) -> int:
        if self._open is None:
            raise RuntimeError("no hay tarea abierta")
        return self._open.get(i, self.base(i))

    def observe(self, i: int, value: int) -> bool:
        """Recibe el valor real tras responder. Devuelve True si hubo que corregir la biblioteca."""
        if self._open is None:
            raise RuntimeError("no hay tarea abierta")
        i, value = operator.index(i), operator.index(value)
        if i < 0:
            raise ValueError("las entradas son índices >= 0")
        if i in self._open or abs(value - self.base(i)) <= self.noise:
            return False
        self.known.append(i)
        self._open[i] = value
        self.mistakes += 1
        return True

    def commit(self) -> int:
        """Archiva la tarea; las filas anteriores no se tocan nunca."""
        if self._open is None:
            raise RuntimeError("no hay tarea abierta")
        self.rows.append([self._open[i] for i in self.known])
        self._open = None
        return len(self.rows) - 1

    def read(self, task: int, i: int) -> int:
        return dict(zip(self.known, self.rows[task])).get(i, self.base(i))

    def to_bytes(self) -> bytes:
        """Archivo completo salvo la base, que vive en el .cprnx del motor."""
        if self._open is not None:
            raise RuntimeError("hay una tarea abierta")
        out = [_HEADER.pack(b"CPRO", self.noise, len(self.known), len(self.rows))]
        out.append(struct.pack(f"<{len(self.known)}I", *self.known))
        for row in self.rows:
            out.append(struct.pack(f"<I{len(row)}q", len(row), *row))
        return b"".join(out)

    @classmethod
    def from_bytes(cls, raw: bytes, base: Callable[[int], int]) -> "OnlineResidualLibrary":
        try:
            magic, noise, n_known, n_rows = _HEADER.unpack_from(raw)
            at = _HEADER.size
            known = list(struct.unpack_from(f"<{n_known}I", raw, at))
            at += 4 * n_known
            rows = []
            for _ in range(n_rows):
                (size,) = struct.unpack_from("<I", raw, at)
                rows.append(list(struct.unpack_from(f"<{size}q", raw, at + 4)))
                at += 4 + 8 * size
        except struct.error as exc:
            raise ValueError("archivo truncado") from exc
        sizes = [len(r) for r in rows]
        if magic != b"CPRO" or at != len(raw) or len(set(known)) != n_known \
                or sizes != sorted(sizes) or (sizes[-1] if sizes else 0) != n_known:
            raise ValueError("archivo corrupto")
        lib = cls(base, noise)
        lib.known, lib.rows = known, rows
        lib.mistakes = n_known
        lib.labels = sum([0, *sizes][: n_rows])
        return lib
