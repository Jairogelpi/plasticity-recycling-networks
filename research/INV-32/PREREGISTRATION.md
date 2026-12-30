# Preregistro Experimental — `INV-32`: Cierre Total de Auditoría de `530bdbe` (Solidez Verificada, Descubrimiento Epistémico Real, Reorganización a Escala 349 y Datos Reales)

**Fecha de preregistro:** 2026-12-30 (redactado **antes** de ejecutar cualquier experimento de `INV-32`, conforme a `AGENTS.md` Regla 2.9).  
**Auditoría abordada:** Los 6 hallazgos externos sobre el commit `530bdbe` (`INV-31` CPRN-X).

---

## 1. Los 6 Hallazgos a Cerrar sin Dejar Cabos Sueltos

1. **Bug matemático 1 (`_sound_diff_bound_bab` descartaba cotas de subcajas certificadas):** corregido acumulando `max_certified_ub` sobre toda partición descargada y validado mediante el contraejemplo exacto 1D del auditor (`0,265625 + 0,234375 = 0,50 > 0,35` rechazado) + 180 pruebas de *fuzzing* adversarial (`0` violaciones de solidez, `0` FA).
2. **Bug matemático 2 (cotas de descendientes desactualizadas en `_pass_pool_shared_relu_atoms`):** corregido con propagación topológica obligatoria a todos los descendientes, guarda monótona de inclusión de dominio (Teorema 11) y rollback atómico + verificador diferencial local $O(k)$ (`indep_verify_local_x1_diff`) válido para cualquier profundidad `D = 1..32`.
3. **Hipótesis epistémica fuerte (`INV-32a`, 5 semillas):** demostrar un régimen donde reorganizar **ANTES** de adquirir el nuevo conocimiento ahorra exactamente **`0 B`** ($B(K_{\text{old}}^{\text{reorg-antes}}) = B(K_{\text{old}}^{\text{raw}})$ porque las 6 habilidades compuestas no lineales tienen rango lineal completo `6/6`), y **SOLO** tras aprender las nuevas experiencias (`T6, T7`) que revelan los mecanismos latentes el sistema reorganiza las 6 antiguas logrando **coste marginal epistémico negativo estricto**:
   $$\Delta B_{\text{epistemic}} \triangleq B(K_{\text{after}}^{\text{reorg-después}}) - B(K_{\text{before}}^{\text{reorg-antes}}) < 0 \qquad (\text{en } 5/5 \text{ semillas}).$$
4. **Superioridad simultánea en memoria Y transferencia frente a `ForwardOnly_CPRN` (`INV-32a`):**
   - Bajo presupuesto compartido ajustado (`B_max = 1.024 B`): `CPRN-X` resuelve más tareas inéditas, con mayor $R^2$ medio y menos memoria que `ForwardOnly_CPRN` (que satura).
   - Bajo presupuesto libre (`N = 15, 25, 40`): demostrar honestamente la comparación entre `CPRN-X` (con destilación más precisa `N_p=768`, `eps_cert=0,008` y principios promovidos limpios) frente a `ForwardOnly_CPRN` y `Scratch`.
   - Además, ejecutar la **suite económica completa de 13 habilidades exactas** (cerrando la discrepancia `11` vs `13` de `INV-31`) reportando explícitamente el control `Reorg-ANTES`.
5. **Reorganización retrospectiva activa a escala de 349 tareas y reproducibilidad del rival híbrido (`INV-32b`):**
   - Incluir `Compact_INT8_Hybrid (h=12 base, h=4 rec)` **directamente en el script publicado**.
   - Ejecutar `INV-30` (349 tareas, `D = 8`, 5 semillas) tanto a `16 KiB` como a presupuesto ajustado **`12 KiB`** activando *Continuous-Stitch* en todas las profundidades `D = 1..32`:
     - Criterio: `reorg_bytes_reclaimed > 0` en **`5/5` semillas** (cerrando el hallazgo de `0 B` recuperados a escala 349), `0` FA, `0` inconsistencias post-recarga, y en `12 KiB` `CPRN-X CERTIFIED-ONLY` supera `5/5` al rival híbrido `Compact_INT8 (h12/h4)`.
6. **Generalización al mundo real (`INV-32c` — *Handwritten Digits* público real en orden inverso):**
   - Aprender primero `8` detectores compuestos reales de grupos de dígitos (`{0,1}, {1,2}, {2,3}, {0,2}, {1,3}, {0,3}, {0,1,2}, {1,2,3}`), ejecutar el control **`Reorg-ANTES`**, aprender después los `4` dígitos individuales reales (`0, 1, 2, 3`) y ejecutar Ciclo 2:
     - Criterio: refactorización certificada real (`all_passed = True`, `0` FA), ahorro neto verificado en disco frente a `Reorg-ANTES` y frente a `ForwardOnly_CPRN`, precisión real en test preservada (`>= 93 %`), transferencia positiva sobre `4` grupos inéditos reales con `N = 40`, y colapso del Kill-Switch.

---

## 2. Criterios de Falsación Honesta

Si en cualquier eje (por ejemplo, transferencia con presupuesto libre frente a `ForwardOnly_CPRN`, o ahorro epistémico en *Digits* reales) el resultado es neutro o negativo, se reportará exactamente tal cual con sus cifras reales, sin ajustar hiperparámetros sobre el conjunto de test ni ocultar regresiones.
