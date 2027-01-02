> **Texto histórico del 2026-12-30, conservado sin cambios.** Describe resultados de INV-00 a INV-31. Varias conclusiones quedaron corregidas, rebajadas o contradichas después. El estado actual está en [README.md](README.md) y la [síntesis](research/SINTESIS_INV59_A_INV72.md). Qué puede citarse y qué no, afirmación por afirmación, en la [auditoría](research/AUDITORIA_INV00_A_INV58.md).

# Certified Plasticity-Recycling Networks (CPRN)

**Redes neuronales de reciclaje certificado de plasticidad.**

> *¿Puede una arquitectura neuronal aumentar progresivamente sus capacidades, manteniendo un presupuesto total comparable, mediante la transformación automática de mecanismos aprendidos en programas independientes y matemáticamente certificados, y reutilizando la capacidad neuronal liberada para aprender nuevos conocimientos?*

---

## Estado del proyecto (2026-12-30)

- **Fase actual:** **v1–v7 + `INV-27` + `INV-28/28b` + `INV-29a/29b` + `INV-30a/30b/30c` COMPLETADOS (`INV-00` a `INV-30c`, 15 Teoremas Lean 4 `0 sorry`, Superación 5/5 en `CERTIFIED-ONLY` frente al Rival `Compact_Recursive_INT8` del Auditor bajo `16 KiB` Reales en Disco, `0` Disminuciones de Cota ni Desbordamientos Post-Recarga, `>= 88,6 %` Menos Ejemplos, Datos Reales frente a Especialistas Fuertes, y Transformer Causal PyTorch `12/12` Certificado)** — **`48/48` pruebas pasando** + **`lake build` (29 jobs, 15 teoremas, 0 `sorry`)**.
- **Resultados verificados más relevantes (2026-12-30):**
  - **`INV-30a` / `INV-30b` / `INV-30c` — Cierre Completo de las 8 Prioridades de Auditoría ([run_inv30a_vs_compact_int8.py](experiments/inv30_complete_closure/run_inv30a_vs_compact_int8.py), [run_inv30b_real_data_vs_specialists.py](experiments/inv30_complete_closure/run_inv30b_real_data_vs_specialists.py), [run_inv30c_pytorch_transformer_closure.py](experiments/inv30_complete_closure/run_inv30c_pytorch_transformer_closure.py)):**
    - **Cierre matemático post-serialización (Prioridades 3 y 4):** redondeo estrictamente conservador hacia arriba `_fp16_ceil` + verificación independiente post-deserialización (`verify_loaded_state_independent(0.35)`) en **16/16 ejecuciones**: **`0` disminuciones de cota tras recarga**, **`0` desbordamientos `> 0,35`**, **`0` fallos de dominio**, **`0` habilidades perdidas**, y separación explícita de `CERTIFIED-ONLY` vs `con respaldos` (y eliminación del recorte artificial `min(0.15, ...)` en `CertRidge`).
    - **Saturación real en `16 KiB` en disco (`D=8, N=349` tareas, 5 semillas) — `CPRN` `CERTIFIED-ONLY` supera `5/5` al rival `Compact_Recursive_INT8` del auditor:** **`CPRN CERTIFIED-ONLY = 206,2 ± 32,4`** (`218,2 ± 27,7` con respaldos; `<= 15,38 KiB` en disco, `eps <= 0,347`, `ok = True`) frente a **`Compact_Recursive_INT8 (+724 B reserva) = 159,2 ± 10,2` (`1,30×` solo certificados, `5/5` victorias, hasta `1,44×`)**, **`Compact_Recursive_INT8 (sin reserva) = 167,8 ± 10,3` (`1,23×`, `5/5` victorias)** y **`Recursive_Cert_Ridge (IBP sin recortar) = 19,6 ± 5,6` (`10,52×`)** (coste de cómputo reportado honestamente: `~92 s` vs `~34 s` al compilar/certificar `~290` tareas).
    - **Escalado en profundidad `D = 1..32` (`16 KiB`) y separación honesta del generador original no contractivo (`D = 4`):** en contractivo `D = 32`, `CPRN CERTIFIED-ONLY = 38/60` en **`9.024 B`** (`eps = 0,297`, `ok = True`) vs `CompactINT8 = 41/60` en **`13.226 B`** sin certificar (`1,47×` más espacio). Por separado, en el generador no contractivo original (`D = 4`, `80` tareas bajo saturación), `CompactRecINT8` sin certificar (`12` neuronas) obtiene `34,8 ± 5,9` frente a `CPRN CERT = 15,6 ± 7,6` (`5,1 KiB`, `eps <= 0,35`, `ok = True`).
    - **Reducción real del coste de aprendizaje (Prioridad 6):** en 10 tareas inéditas `D = 8`, `CPRN (|K_t| = 49)` alcanza **`R² = 0,8257 >= 0,80` en solo `N = 40` ejemplos y `180` pasos**, mientras una red más ancha desde cero (`24` neuronas, `320` pasos) queda en `0,0388` (`+78,7 pp`) y no alcanza `0,80` ni en `N = 350` (`0,6543` → **`>= 88,6 %` menos ejemplos y `43,8 %` menos pasos de gradiente**).
    - **Datos reales públicos frente a especialistas fuertes (`INV-30b`, Prioridad 7):** en **California Housing real (`20.640` bloques)**, `CPRN` logra **`R² = 0,7173` en solo `251 B` certificados (`eps = 0,0076`, `ok = True`)**, superando a **`Ridge` (`0,6446`)** y a **`RandomForest` (`0,6624`, `701 KB` → `2.795×` menor)** con colapso Kill-Switch `-0,1153`; en **Wine** `98,11 %` vs `LogReg 90,57 %`; en **Breast Cancer** `95,86 %`; y en **Digits (`55` tareas @ `4 KiB`)** `32` certificadas (`97,64 %` acc media, `0` fallbacks, `3.287 B`) empatando con `CompactINT8 (+res)` (`33`, `97,54 %`) mientras `RandomForest` no cabe (`0` en `4 KiB`).
    - **Transformer causal PyTorch de 4 capas (`INV-30c`, Prioridad 8):** **`12/12` (`100 %`) bloques MLP GELU certificados por CROWN** (`max_bound = 0,00787 <= 0,45`, **`0` disminuciones tras recarga**, `active_norm = 0,0`, **`100,0 %` enrutamiento causal solo prefijo de 16 tokens**), **`1,82` PPL** tras recargar `.cprn_tf` frente a **`730,16` PPL** del Transformer secuencial estándar (`401×` mejor) y **`2,39×` compresión en disco**.
  - **`INV-29a` & `INV-29b` — Cierre Total de los 4 Fallos de Auditoría, Composición Profunda Estable (`D = 1 → 32`), Rivales Recursivos Equivalentes y Datasets Reales Públicos ([run_inv29a_deep_and_recursive_rivals.py](experiments/inv29_audit_closure/run_inv29a_deep_and_recursive_rivals.py), [run_inv29b_real_world_data.py](experiments/inv29_audit_closure/run_inv29b_real_world_data.py)):**
    - **Lean 4 (`15` teoremas, `0 sorry`):** añadidos Teorema 14 (`contractive_depth_error_bound`, cota uniforme $\varepsilon_{\text{total}}(D) \le \frac{\varepsilon_0}{1 - p/q}$ para toda profundidad $D \in \mathbb{N}$) y Teorema 15 (`enforced_global_eps_sound`) en [CompositionDomain.lean](theory/lean/CPRN/CompositionDomain.lean).
    - **Cierre verificado de los 4 bugs de la auditoría (`0cad78c`):** (A) persistencia binaria compacta `.cprn` (`10.037 B` reales en disco en semilla 42 `D=4` frente a `22.646 B` JSON+hex previos, siempre `<= 16.384 B`); (B) serialización completa de `neural_fallbacks` (`20 → 20`, **`0` habilidades perdidas**, `reload_max_diff = 0,0`, tarea 57 preservada al 100 %); (C) `verify_ridge_ibp_formal` real en dominio continuo para `Recursive_Cert_Ridge_RealIBP` (`0` FA); y (D) aplicación estricta de `max_total_eps = 0,35` en **100 %** de habilidades aceptadas (`max_acc_eps = 0,026–0,350 <= 0,35` en `D = 1..32` y las 5 semillas!).
    - **Composición profunda estable `D = 1 → 32` @ `16 KiB` reales en disco vs Rivales Recursivos Equivalentes (`RecINT8`, `RecFP16`, `RecCertRidge` con IBP real):**
      - `D = 4`: **`CPRN = 50/60`** (`R²=0,818`, `6.483 B` en disco, `eps=0,349`) vs `RecINT8 = 48`, `RecFP16 = 22`, `RecCertRidge = 5`.
      - `D = 8`: **`CPRN = 50/60`** (`R²=0,794`, `8.000 B` en disco, `eps=0,350`) vs `RecINT8 = 41`, `RecFP16 = 11`, `RecCertRidge = 2`.
      - `D = 16`: **`CPRN = 41/60`** (`R²=0,761`, `15.529 B`, `eps=0,346`) vs **`RecINT8 = 21` (`1,95×`)**, **`RecFP16 = 0`**, **`RecCertRidge = 0`**.
      - `D = 32`: **`CPRN = 13/60`** (`R²=0,723`, `102` totales, `15.477 B`, `eps=0,350`, `lost=0`, `Kill0=0`) vs **`RecINT8 = 0/60`**, **`RecFP16 = 0/60`**, **`RecCertRidge = 1/60`**.
    - **Aislamiento causal del reciclaje certificado (5 semillas `42, 101, 202, 303, 314159`, `D=8, N=249` @ `16 KiB` reales en disco):** **`CPRN = 117,0 ± 22,5`** (`5/5` victorias; `<= 15,5 KiB` en disco, `eps <= 0,350`, `lost = 0`) frente a **`Recursive_Frozen_INT8` (mismo selector recursivo + mismo entrenamiento) `64,8 ± 3,8` (`1,81×`, hasta `2,34×`)**, `Recursive_Frozen_FP16 39,2 ± 2,9` (**`2,98×`**) y `Recursive_Cert_Ridge (IBP real) 15,4 ± 3,7` (**`7,60×`**).
    - **Validación en 4 datasets reales públicos (`INV-29b`, cero generadores sintéticos):** (1) **Handwritten Digits real** (`55` tareas visuales en `4 KiB` reales en disco): **`CPRN = 32` resueltas (`97,64 %` precisión media, `32/32` certificadas, `0` fallbacks, `3.274 B` en disco, `eps=0,167 <= 0,35`, `0/33` FA)** frente a **`RecINT8 = 19` (`1,68×`)** y `Kill0 = 44,7 %`; (2) **US Census California Housing real** (`20.640` bloques, Norte → Sur con `N = 50`): `R² = 0,6265` en precio real del Sur (`+21,98 pp` sobre Scratch, `1.395 B` en disco, `eps = 0,145`, `0/4` FA, Kill-Switch `-0,1572`); (3) **Wisconsin Breast Cancer (`96,45 %`) + Clinical Diabetes (`R² = 0,2429`)** ambos certificados `<= 0,35` en `458 B` (`0/2` FA).
  - **`INV-28` & `INV-28b` — Refutación Adversarial Definitiva (`4.096` tareas, `12` métodos reales), Ley de Escala en Profundidad (`D = 1 → 32`) y Solidez Formal End-to-End ([run_inv28.py](experiments/inv28_adversarial_refutation/run_inv28.py), [run_inv28b_depth_scaling.py](experiments/inv28_adversarial_refutation/run_inv28b_depth_scaling.py), [cprn_v28_engine.py](architecture/cprn_v28_engine.py), [independent_binary_verifier.py](architecture/verifier/independent_binary_verifier.py)):**
    - **Cierre matemático definitivo del escape de dominio (`2,825 > 2,7`):** **3 nuevos teoremas formales en Lean 4 (`0 sorry`, total `13` teoremas)** en [CompositionDomain.lean](theory/lean/CPRN/CompositionDomain.lean) (`compositional_domain_inclusion`, `recursive_error_accumulation`, `multi_channel_error_accumulation`) + **códec binario adaptativo por canal `C2`** + **verificador binario 100 % independiente sin código compartido** ([independent_binary_verifier.py](architecture/verifier/independent_binary_verifier.py)) + prueba de regresión permanente [test_inv28_soundness_and_domain_inclusion.py](tests/test_inv28_soundness_and_domain_inclusion.py) (**`0`** falsas aceptaciones, **`0`** escapes de dominio, discrepancia de ejecución independiente `<= 2,7e-7`).
    - **Frontera honesta de regímenes — dónde gana `INT8+Ridge` y dónde gana CPRN (`INV-28`, preregistrado en [PREREGISTRATION_INV28.md](experiments/inv28_adversarial_refutation/PREREGISTRATION_INV28.md)):**
      - **Regime A (composiciones lineales planas @ `16 KiB`, 1.024 tareas):** **`INT8+Ridge` (sin certificar, `22 B/tarea`) gana `688`**, `Cert_Ridge` obtiene `398` y **`CPRN = 352`** (certificado, `0,88×` vs `Cert_Ridge`), delimitando con transparencia que en lecturas lineales planas sin profundidad recursiva un predictor lineal comprimido sin certificar es más barato por byte.
      - **Regime B (composiciones recursivas no lineales Profundidad-4 a través de `8 / 16 / 32 / 64 KiB` hasta `4.096` tareas, los `12` métodos ejecutados realmente):**
        - **`8 KiB` (`1.024` tareas):** **`CPRN = 96`** (`56,9 B/almacenada`, `85,3 B_total/resuelta`) vs `INT8+Ridge = 78` (`1,23×`), `MoCL = 54` (`1,78×`), **`Cert_Ridge = 49` (`1,96×`)**, `Indep = 12`, `PackNet = 10`, `NoReuse = 11`, `Kill0 = 0`.
        - **`16 KiB` (`1.024` tareas):** **`CPRN = 178`** (`59,9 B/alm`, `92,0 B/res`) vs `INT8+Ridge = 152` (`1,17×`), **`Cert_Ridge = 94` (`1,89×`)**, **`MoCL = 86` (`2,07×`)**, `Indep = 13`, `PackNet = 10`, `NoReuse = 14`, `Kill0 = 0`. Multi-semilla (3 semillas): `174,7 ± 11,3` vs `148,0 ± 39,4`; semilla ciega `314159`: `159` vs `161` (`0,99×` empate estadístico vs `INT8+Ridge` sin certificar).
        - **`32 KiB` (`1.024` tareas):** **`CPRN = 335`** (`60,9 B/alm`, `97,8 B/res`) vs `INT8+Ridge = 210` (`1,60×`), **`Cert_Ridge = 173` (`1,94×`)**, **`MoCL = 160` (`2,09×`)**, `Indep = 15`, `PackNet = 11`, `Kill0 = 0`.
        - **`64 KiB` (`4.096` tareas):** **`CPRN = 645`** (`61,4 B/alm`, `101,6 B/res`) vs `INT8+Ridge = 551` (`1,17×`), **`Cert_Ridge = 336` (`1,92×`)**, **`MoCL = 312` (`2,07×`)**, `Indep = 19` (`33,9×`), `PackNet = 11` (`58,6×`), `Kill0 = 0`.
      - **Regime C (generador desconocido `softplus/racional/arctan` + orden barajado + 25 % tareas independientes @ `16 KiB`, ciega `314159`):** `INT8+Ridge = 302`, **`CPRN = 230`**, `MoCL = 133` (`1,73×`), `Indep = 78` (`2,95×`) — confirma honestamente que en mezclas dominadas por combinaciones lineales `INT8+Ridge` sin certificar retiene ventaja.
    - **Ley de Escala en Profundidad Composicional (`INV-28b`, `D ∈ {1, 2, 4, 8, 16, 32}` @ `16 KiB` + Control Justo Sin Reciclaje a Igual Presupuesto `Equal_Budget_Frozen_NoRec` sin límite mecánico de 2 ranuras):**
      - **`D = 1`:** `CPRN = 59/60` (`R²=0,940`, `67` tot) vs `Ridge = 60/60` (`R²=0,960`, `68` tot), `MoCL = 59/60`, **`FairNoRec = 35/60` (`43` tot)**.
      - **`D = 2`:** **`CPRN = 39/60` (`R²=0,787`, `51` tot)** vs `MoCL = 21/60` (`33` tot, `1,55×`), `Ridge = 16/60` (`24` tot, `2,13×`), **`FairNoRec = 7/60` (`17` tot, `3,00×`)**.
      - **`D = 4` (punto óptimo composicional):** **TODOS los rivales colapsan a `0/60` en la frontera** (`Ridge 0/60 R²=0,306`, `MoCL 0/60 R²=0,371`, `FairNoRec 0/60`), mientras **`CPRN` resuelve `23/60` (`R²=0,703`, `40` totales = `3,08×` MoCL, `5,00×` Ridge/CertRidge y `3,33×` `FairNoRec`)**, con `0/80` FA y `Kill0 = 0`!
      - **`D = 8 → 16 → 32` (límite teórico de acumulación Lipschitz predicho por el Teorema 13 de Lean 4):** los rivales caen a `R² = 0,14 → -0,12 → -0,15` (`0/60`); `CPRN` conserva una ventaja sostenida de **`+0,30` a `+0,42` puntos de `R²`** (`0,563 → 0,260 → 0,177`; `1,42×–1,92×` totales; `2,30×` vs `FairNoRec` en `D=32`), pero la cota acumulada Lipschitz crece (`0,65 → 7,94 → 63,1 → 106,2`) degradando también a `CPRN` más allá de `D = 8`, descubriendo experimentalmente el techo exacto de profundidad sin contractividad estricta ($L < 1$).
    - **Ciclo completo en subproceso limpio del SO + Aceleración progresiva + Odoo entre empresas (`INV-28` Regime D):**
      - **Subproceso OS limpio ([clean_process_reboot_worker.py](experiments/inv28_adversarial_refutation/clean_process_reboot_worker.py)):** carga `100` habilidades desde disco (`28.874 B`, `2,392 MB` RAM pico real), `active_weight_norm = 0,0`, **`30/30` reconstrucción exacta (`max_diff = 0,0`)**, aprende **`10` tareas recursivas nuevas tras el reinicio (`R² = 0,9280`)** con **`0,0` olvido** en las anteriores.
      - **Aceleración progresiva:** con `|K_t| = 100`, en `N = 40` ejemplos CPRN obtiene `R² = 0,6544` vs `0,3486` desde cero (**`+30,58 pp`**, superando con `N = 40` lo que la red desde cero logra en `N = 120`, `~67 %` menos ejemplos para `R² = 0,65`), aunque ninguno alcanzó el umbral preregistrado `0,85` en `N = 220` (`0,7792` vs `0,7432`).
      - **Transferencia Odoo Empresa A → Disco en Frío → Empresa B (neural-only):** `+7,68 pp` sobre Empresa B desde cero (`0,7400` vs `0,6632`, `0/4` FA) y **colapso total del Kill-Switch** (`0,7400 → -0,7618`, `-150,2 pp`).
  - **`INV-27` — Choque de Saturación bajo Presupuesto Total Estricto Igualado (`B_max = 16.384 B`, 2 familias independientes suaves no-ReLU × `300` tareas = `600` tareas, `5` semillas ± IC 95 % + semilla ciega `9999`, [run_inv27.py](experiments/inv27_saturation_showdown/run_inv27.py), preregistrado en [PREREGISTRATION_INV27.md](experiments/inv27_saturation_showdown/PREREGISTRATION_INV27.md)):**
    - **Nueva arquitectura residual + códec binario neural-only ([bitmask_binary_codec.py](architecture/compiler/bitmask_binary_codec.py)):** conexión residual `w_skip` + umbral proximal group-L1 + plegado algebraico exacto de unidades ReLU + eliminación de canales muertos + empaquetado binario `int8` por máscara de bits verificado directamente sobre los bytes deserializados (`47,9–52,3 B/tarea` incluyendo cabecera, interfaz y certificado de `16 B`, **`0/2.959` falsas aceptaciones** en controles negativos, `cold_reboot_max_diff = 0,0` y `active_norm = 0,0`).
    - **Familia A (`scientific_physics`, 5 semillas @ `16 KB` exactos):** **CPRN `254,4 ± 36,6`** (`5/5` victorias) frente a **Redes Congeladas INT8 con transferencia `69,6` (`3,66×`)**, Regresión Simbólica Directa `131,0 ± 8,5` (`1,94×`), INT8 sin transferencia `36,0` (`7,07×`), FP16 `23,8` (`10,69×`), PackNet real `22,2` (`11,46×`), FP32 `14,0` (`18,17×`) y Experience Replay `8,0` (`31,8×`). **Semilla ciega `9999`:** **`208` vs `72` (`2,89×`)**. **Transferencia neuronal (`N=45`):** **`R² = 0,9068` vs `0,5374` (`+36,93 pp`, `5/5`)**. **Kill-Switch (`0` pasos):** **`0/60` (`R² = -0,6318`)**.
    - **Familia B (`enterprise_odoo`, 5 semillas @ `16 KB` exactos):** **CPRN `252,8 ± 32,4`** (`5/5` victorias) frente a **Redes Congeladas INT8 con transferencia `70,4 ± 3,0` (`3,59×`)**, Regresión Simbólica Directa `70,2` (`3,60×`), INT8 sin transferencia `30,4` (`8,32×`), FP16 `19,4` (`13,03×`), PackNet real `18,4` (`13,74×`), FP32 `14,2` (`17,80×`) y Experience Replay `6,8` (`37,18×`). **Semilla ciega `9999`:** **`255` vs `74` (`3,45×`)**. **Transferencia neuronal (`N=45`):** **`R² = 0,8892` vs `0,5231` (`+36,61 pp`, `5/5`)**. **Kill-Switch (`0` pasos):** **`0/60` (`R² = -0,4752`)**.
  - **`v7` GPU Real `123,85M` (Escala Exacta GPT-2 Small en Kaggle NVIDIA Tesla T4, `0 €`, `Q/K` FP16 en subespacio compartido + enrutamiento estrictamente causal sobre prefijo de 32 tokens sin *lookahead*, [v7_124m_gpu_results.json](experiments/v6_gpu_native_shared/v7_124m_gpu_results.json)):**
    - **Certificación de Atención a `d_model = 768` desbloqueada (`0/48 -> 42/48`):** **`42/48` bloques de Atención certificados** (`12/12` en Wikipedia, `11/12` en Python y Científico; `mean_attn_upper` cae un **`-96,0 %`**, de `26,27` a **`1,051 <= 1,5`**) + **`37/48` MLPs** (`0,324 <= 0,35`), con **`0/96` falsas aceptaciones** y disciplina estricta de cero-bypass (`17` fallbacks FP16).
    - **Memoria real medida en GPU para los 4 dominios < modelo original:** **`226,91 MB`** totales reales en los 4 dominios frente a **`247,70 MB`** del modelo original de 1 solo dominio (`17,99 MB` en Python = `9,45×` compresión real).
    - **Enrutamiento estrictamente causal (solo 32 tokens pasados, PPL evaluada estrictamente en tokens futuros `32..127`):** **`99,41 %`** de acierto (`100 %` Stories/Wikipedia, `98,44 %` Python, `99,22 %` Científico, **`100,0 %`** OOD) y **`809,83` PPL** tras borrar las 12 capas a `0,0` frente a **`4.310,22` PPL** del LM secuencial estándar (**`5,32×` mejor**).
    - **CUDA Graphs real en Tesla T4 (`batch = 1, 16, 32`):** **`2,0×` menos VRAM de KV-cache** (`151 → 75,5 MB`) y **`1,56×` *end-to-end* incluyendo `lm_head` de `50.257`** (`12.900,7` vs `8.289,7` tok/s en `b=32`) / **`1,67×`** en cuerpo Transformer (`b=16`).
  - **`INV-26` (Edición Endurecida Sin Atajos) — Demostración Causal del Reciclaje de Plasticidad y Transferencia Positiva Neuronal (`experiments/inv26_causal_plasticity_recycling/run_inv26.py`):**
    - **Diseño sin atajos (`AGENTS.md` Regla 3.7):** un **único núcleo físico unificado de 2 ranuras** (`in_dim=16, hidden=14`) aprende las **14 tareas secuenciales** sobre **funciones suaves no-ReLU** (`sin`, `tanh`, `exp`, `x²`, `x_i·x_j`), con **2 habilidades distractoras irrelevantes en $K_t$** (sin selección oráculo) y barrera estricta neural-only (el compilador recibe **exclusivamente los pesos del `PlasticSlot`**).
    - **Prueba obligatoria Kill-Switch (`0` pasos neuronales) superada en los 3 ejes:** al desactivar el entrenamiento neuronal en el mismo código, las tareas base colapsan de **`R² = 0,9887` a `-1,0826`**, las compuestas (`N = 45`) de **`0,8568` a `-2,0175`**, y el enrutamiento real de extremo a extremo de **`0,9870` a `-2,8514`**.
    - **Certificación continua Z3 `14/14` (`0/14` falsas aceptaciones) + borrado físico (`norm = 0,0`) + reinicio en frío desde disco (`max_diff = 0,0`):** frente a **PackNet ejecutado realmente** (`2/14` en 2 ranuras; `6/14` en 6 ranuras).
    - **Transferencia neuronal real frente a Especialistas Independientes Comprimidos (ejecutados realmente con mayor anchura `18` vs `14` y sin `K_t`):** **`+12,57 pp`** a igual presupuesto de `45` ejemplos (`0,8568` vs. `0,7311`), **`50,0 %` menos ejemplos** (`45` vs. `90`) y **`25,0 %` menos pasos de gradiente**.
    - **Enrutamiento autónomo real de extremo a extremo sobre las tareas compiladas (`[-1, 1]^8`):** **`900/900`** consultas estrictamente dentro del dominio certificado, **`100,0 %`** acierto de enrutamiento, **`R² = 0,9870`** sin `task_id` y **`100,0 %`** abstención OOD.
  - **`v6` GPU Real `123,85M` (Escala Exacta GPT-2 Small en NVIDIA Tesla T4 gratuita de Kaggle, `0 €`, [v6_124m_gpu_results.json](experiments/v6_gpu_native_shared/v6_124m_gpu_results.json)):**
    - **Logros medidos en GPU real:** **`99,81 %`** de enrutamiento autónomo sin `domain_id` (`100 %` Stories/Wikipedia/Científico, `99,22 %` Python, **`100,0 %`** abstención OOD); perplejidad media autónoma **`783,90`** tras borrar a cero las 12 capas activas frente a **`3.818,00`** del LM secuencial estándar (**`4,87×` mejor**, `-82,7 %` en Stories y `-85,2 %` en Wikipedia); **`34/48`** MLPs GELU certificados por CROWN endurecido (`mean_mlp_upper = 0,312 <= 0,35`, **`0/96` falsas aceptaciones**); y con **`torch.cuda.CUDAGraph` + QKV fusionado + KV estático**, el *decode* GPU pasa de `0,95×` (`v4` eager) a **`1,17×–1,20×` reales incluyendo `lm_head` de `50.257`**.
    - **Hallazgo científico honesto (disciplina cero-bypass):** bajo disciplina estricta de cero-bypass, **`0/48`** bloques de Atención superaron `eps = 1,5` (`mean_attn_upper = 26,27`) al combinar `int8` de bajo rango con el producto bilineal `Q K^T` a `d_model = 768`; al mantener correctamente los 48 bloques de Atención en respaldo neuronal FP16 (`62` fallbacks), el KV-cache quedó en `1,0×`, el coste medido en `90,37 MB/dominio` y el *decode* limitado a `1,20×` (mostrando con precisión que certificar Atención a escala `124M+` exige mantener `Q/K` activos en FP16 o relajaciones CROWN bilineales más ajustadas).
  - **Solidez formal blindada contra todos los contraejemplos de auditoría (`tests/test_audit_soundness_regressions.py`):**
    - Mínimo exacto de `tanh-GELU` (`[-0.7525, -0.7524]`, redondeo saliente IEEE-754) en `deep_crown_verifier.py`.
    - Distinción estricta en `composer.py` entre ajuste empírico (`status="EMPIRICAL_ONLY"`, `certified_upper_bound=None`) y certificación universal en dominio continuo mediante **Z3 QF_LRA** (`verify_composition_against_neural_z3`, que detecta y rechaza automáticamente un bulto estrecho oculto entre muestras de entrenamiento).
  - **Enrutamiento Autónomo en 4 Corpus Reales de Texto (`v5_transformer_audit_results.json`):** **`99,43 %`** de acierto sin `domain_id` (`100 %` Narrative/Lean/LaTeX, `98,55 %` Python fuera de archivo, **`100,0 %`** abstención OOD, `34,1 KB`) + bloqueo estricto de programas `REJECTED`. (Las tablas de proyección multi-dominio se etiquetan explícitamente como proyección analítica; las mediciones reales en GPU con subespacio compartido + CUDA Graphs viven en `experiments/v6_gpu_native_shared/`).
  - **Compresión amortizada por banco compartido en 500 matrices (`v5_sublinear_500_tasks.py`, contabilidad auditada con enrutador real `528 B/habilidad`):** **`500/500`** certificadas IBP (`0/50` FA, `484/500` reutilización pura, saturación en `28` átomos con pendiente marginal constante `~123 B/tarea` en biblioteca), **`2,75×`** menos memoria de biblioteca (`59,5 KB` vs. `164,0 KB`) y **`1,32×`** en $B_{\text{total}}$ incluyendo los `264 KB` exactos del enrutador de 500 firmas en ambos métodos, con **`1.000/1.000`** consultas estrictamente dentro de `[-0,5, 0,5]^64` (`100 %` acierto + `100 %` OOD).
  - **Reproducción externa independiente:** [REPRODUCE.md](REPRODUCE.md), [reproduce_all.py](reproduce_all.py), [Dockerfile](Dockerfile) y [CITATION.cff](CITATION.cff).
  - **Lean 4 (`theory/lean/`):** 10 teoremas formales compilados sin `sorry` + ejecutable `cprncheck.exe` con auditoría `#print axioms`.
  - **v2 PyTorch Visión Continua — 10-Task Permuted-MNIST real (`MNIST 28×28`, $d=784$):** CPRN v2 (Coupled Differential-CROWN + SVD+`int8` en 1 ranura reciclada) obtiene **`90.05%` de precisión media**, **`91.25%` en tarea 10** (vs PackNet `82.80%`), **`0.00%` olvido** tras borrar pesos, **`10/10` certificadas** (`0/10` falsas aceptaciones), usando **`372 KB`** (**`2.17×` menos memoria que PackNet `809 KB`** y **`2.10×` menos que WSN Huffman `784 KB`**, **`2.24×` más precisión/MB**) y ejecutando más rápido (`6.36 s` vs `9.92 s` / `16.43 s`).
  - **v2 PyTorch IA Científica — 10 ecuaciones reales de Feynman + 2 controles negativos:** recupera fórmulas simbólicas SymPy cerradas en **`9/10` leyes** (`27–70 B`, `R²_ID = 0.9964`, `R²_OOD = 0.9995` en extrapolación `1.5×`, frente a PackNet `-5300.1`), rechaza **`2/2` controles negativos** (`0%` falsas aceptaciones simbólicas) y alcanza **`0.9093` de `R²` medio en las 12 tareas mixtas** (superando a regresión simbólica directa `0.8322`).
  - **v4 GPU CUDA Real (`NVIDIA Tesla T4`, `51.08M` parámetros, 8 capas Transformer completas, vocabulario GPT-2 BPE `50,257`, `0` capas congeladas, €0 en Colab):**
    - Colapsa la cota formal de Atención **`-90.01%`** (`31.62 → 3.16`, `10.0×` más ajustada) y la del MLP GELU **`-93.07%`** (`0.333 → 0.0231`, `14.4×` más ajustada), con **`0/64` falsas aceptaciones** en controles negativos.
    - Tras borrar a cero **las 8 capas completas (Atención + MLP)**, conserva **TinyStories en `324.86` PPL** frente a **`839.70` PPL** del LM estándar secuencial (**`-61.3%` mejor**) y **Python en `101.66`** frente a **`139.83`** (`1055.5` vs `1073.4` media global).
    - En inferencia CUDA real sobre Tesla T4: **`1.69×` aceleración real en *prefill*** (`7.21 → 4.26 ms`) y **`4.0×` menos VRAM de KV-cache** (y hallazgo honesto de hardware: en *decode* eager-Python con `lm_head` de `50,257`, el overhead de lanzamiento de kernels domina a `0.95×`, motivando CUDA Graphs / C++ vLLM).
  - **v4 Full-Layer Transformer (`Atención 8→2 + MLP 1024→128`, CERO capas congeladas) + Motor Autoregresivo KV-Cache + SDPA (FlashAttention) / Adaptador vLLM (`architecture/inference/cprn_kv_engine.py`):**
    - Nuevo verificador formal matemático de **Atención Multicabeza** (`verify_attention_equivalence`, `0/32` falsas aceptaciones en controles negativos): colapsa la cota formal de Atención **`-96.08%`** (`37.29 → 1.46`, `25.5×` más ajustada) y la del MLP GELU **`-97.65%`** (`0.624 → 0.0147`, `16/16` certificadas vs `0/4` *post-hoc*).
    - **Cero capas congeladas:** tras borrar a cero **TODA la Atención (`Q,K,V,O`) y TODO el MLP** en las 4 capas, mantiene **`101.36` PPL media** (`0.0` olvido vs `152.44` del Transformer estándar), **`11.72×` compresión de capa completa/dominio** (`2.74×` menos memoria total) y **`4.0×` menos KV-cache**.
    - **Aceleración real *end-to-end* ENCIMA de KV-Cache + PyTorch SDPA (`batch=16, 64→64` tokens):** **`3.53×` prefill**, **`2.16×` KV-decode** y **`2.26×` tokens/s totales** (**`16,204` vs `7,170 tokens/s`**).
  - **v3 Escala Real — Split-CIFAR-100 (`100` clases RGB, `ResNet-18`) y Modelo de Lenguaje Causal de `11.53M` parámetros (`6` capas, 4 corpus reales):**
    - **Split-CIFAR-100:** CPRN v3 gana en **todas las métricas**: **`82.18%`** precisión media (vs WSN `81.55%`, PackNet `78.77%`, Dense `17.91%`, ReDo `17.40%`), **`87.30%`** plasticidad en Tarea 10, **`0.00%` olvido**, **`10/10` certificadas CROWN** (`0/10` falsas aceptaciones), **`343 KB`** (**`2.08×` menos memoria que PackNet** y **`2.02×` menos que WSN**) y más rápido (`3.76 s`).
    - **LM Causal Nativo `11.53M` (`TinyStories`, `WikiText-2`, `Python`, `Científico`):** **`24/24` (`100%`) bloques MLP GELU certificados** (`0/24` falsas aceptaciones), cota CROWN colapsada un **`-92.30%`** (`0.4896 → 0.0377`, **`13.0×` más ajustada**), perplejidad media **`104.00`** tras borrar los 6 MLPs a cero (vs `159.86` del LM secuencial estándar, que se dispara a `351.79` en TinyStories), **`11.94×` compresión MLP/dominio** (**`2.36×` menos bytes totales** `27.82 MB` vs `65.60 MB`) y **`5.88×` aceleración MLP medida**.
  - **v3-alpha Transformer Causal Nativo desde cero (PyTorch, 4 capas, `806K` parámetros, 6 tareas secuenciales):** resuelve directamente el muro *post-hoc* de GPT-2: entrenando desde cero con pérdida CPRN, **Coupled Differential-CROWN certifica `24/24` (`100%`) bloques MLP GELU (`512 → 64`, `8×` + `int8`)** con **`0/24` falsas aceptaciones**, colapsa la cota formal CROWN un **`-91.79%`** (`0.2783 → 0.0228`, `12.2×` más ajustada que el estándar *post-hoc*), logra **`0.00%` olvido** tras borrar a cero los 4 MLPs activos (`99.5%` en las 4 tareas resueltas; `68.0%` global vs `33.2%` Transformer estándar secuencial), **`6.85×` aceleración real medida** y **`3.79×` menos memoria total** que adaptadores MLP congelados (`3.63 MB` vs `13.76 MB`).
  - **v2 PyTorch LLM Abierto — `gpt2` (124M) real (`transformer.h[k].mlp`, `3072 → 256` GELU):** **`14.85×` aceleración real medida** en MLP (`R² = 0.9115`), **`0/4` falsas aceptaciones**, y el entrenamiento consciente de verificación (`SET`) reduce la cota formal CROWN un **`-25.3%`** (`-31.5%` en capa 0), documentando además honestamente el límite de certificación *post-hoc* en LLMs densos preentrenados (`0/4` bajo $\varepsilon=1.5$ sin preentrenamiento orientado a consolidación).
  - **v1 + Bloque 4 SOTA Factorizado (`INV-14`–`INV-19`):** a **100 tareas**, CPRN Factorizado (SVD + `int8`) resuelve **`100/100`** (`R²=0.9832`, `0.000` olvido tras borrar `PlasticCore`) en **`18,115 B`** (**`3.06×` menos bytes que PackNet `55,440 B`**, **`3.92×` más tareas/KB**, **`3.51×` menos bytes que Soft-WSN**). En la **semilla ciega `7777`** ($N=50$): **`50/50`** (`R²=0.9878`, `10,313 B` = `2.87×` menos que PackNet).
  - **Mecanismos con estado (`architecture/stateful/`):** 4 sistemas dinámicos en 1 ranura reciclada, certificados para toda longitud ($\rho = 0.825$, probado en Lean 4) y validados en $L=300$ ($15\times$ entrenamiento) con `wipe_diff = 0.0`.
  - **Fase V (`applications/`):** IA científica (`12/12`, `4.00×` menos bytes), Robótica en borde (`15/15`, `4.72×` menos bytes, `9.46×` aceleración real de reloj), Odoo auditable (`10/10` exportadas a Python puro `odoo_exported_rules.py`) y MLP/Agentes (`20/20`, `13.01×` FLOPs consolidados).
  - **Publicación (`publications/`):** 6 figuras Matplotlib (300 DPI) en `publications/figures/`, manuscrito Markdown [publications/CPRN_MANUSCRIPT.md](publications/CPRN_MANUSCRIPT.md) y artículo maquetado en LaTeX [publications/cprn_arxiv.tex](publications/cprn_arxiv.tex) + PDF compilado [publications/cprn_arxiv.pdf](publications/cprn_arxiv.pdf).

Ver el análisis completo en [sota/NOVELTY_MATRIX.md](sota/NOVELTY_MATRIX.md) y [sota/PAPERS.md](sota/PAPERS.md).

---

## Principio de funcionamiento

En lugar de congelar pesos indefinidamente hasta saturar la red (como PackNet/WSN) o reiniciar solo neuronas inactivas perdiendo conocimiento antiguo (como Continual Backprop/ReDo), CPRN desacopla **plasticidad** y **estabilidad** en dos medios acoplados:

$$M_t = (N_{\theta_t}, K_t)$$

- **$N_{\theta_t}$ (núcleo neuronal plástico):** descubre y aprende nuevas capacidades bajo presupuesto fijo.
- **$K_t$ (memoria algorítmica certificada):** almacena programas independientes $p$ acompañados de dominio certificado $D$, cota de error $\varepsilon$, contrato de interfaz y prueba de no interferencia causal.

```
Experiencias / Tareas
        │
        ▼
[Plastic Core N_theta] ──► [Mechanism Discovery & Interface Learner]
        ▲                                      │
        │                                      ▼
[Plasticity Recycler]                [Knowledge Compiler]
(retira solo pesos                             │
 con sustitución                               ▼
 y no-interferencia                  [Formal Verifier]
 certificadas)                         /            \
        ▲                         Aceptado       Rechazado / Indeterminado
        │                            │                        │
        └───────── [Knowledge Registry K_t]          Conservar en N_theta
                             │
                             ▼
            [Knowledge Router & Economic Controller]
                             │
                             ▼
            [Compositional Learner -> Siguiente etapa]
```

> **Principio crítico:** no todo conocimiento es consolidable (teorema de conteo / incompresibilidad). La arquitectura debe decidir explícitamente qué consolidar y qué conservar en formato neuronal.

---

## Componentes fundamentales

| Componente | Carpeta | Responsabilidad |
|---|---|---|
| **Plastic Core** | `architecture/plastic_core/` | Aprender nuevas capacidades con parámetros modificables y sesgo favorable a la consolidación. |
| **Mechanism Discovery** | `architecture/mechanism_discovery/` | Descubrir circuitos/mecanismos aprendidos y sus dependencias causales. |
| **Interface Learner** | `architecture/interface_learner/` | Identificar entradas, salidas, dominios y estados internos de cada mecanismo. |
| **Knowledge Compiler** | `architecture/compiler/` | Compilar mecanismos descubiertos en programas independientes ejecutables. |
| **Formal Verifier** | `architecture/verifier/` | Certificar equivalencia funcional ($\sup_{x \in D} d(f_\theta(x), p(x)) \le \varepsilon$) y no interferencia causal. |
| **Knowledge Registry** | `architecture/knowledge_registry/` | Almacenar programas, versiones, contratos, dependencias y certificados verificables. |
| **Knowledge Router** | `architecture/router/` | Seleccionar entre ejecución simbólica certificada y ejecución neuronal. |
| **Plasticity Recycler** | `architecture/plasticity_recycler/` | Retirar y reinicializar únicamente los recursos neuronales cuya sustitución esté certificada. |
| **Compositional Learner** | `architecture/compositional_learner/` | Componer capacidades en $K_t$ con el núcleo plástico para aprender nuevas tareas. |
| **Economic Controller** | `architecture/economic_controller/` | Evaluar si consolidar un mecanismo compensa en memoria y cómputo totales. |

---

## Hoja de ruta científica (Fases I–V)

| Fase | Investigaciones | Objetivo principal | Estado |
|---|---|---|---|
| **Fase I. Originalidad y fundamentos** | `INV-00.01`–`INV-00.04`, `INV-01.01`–`INV-01.03` | Revisión sistemática de literatura y patentes, reproducción de rivales, límites matemáticos de consolidación, identificabilidad causal y compresión. | **Completada** (`INV-00` + `INV-01` verificadas con SymPy/Z3) |
| **Fase II. Descubrimiento del mecanismo** | `INV-02`–`INV-08` | Descubrimiento de mecanismos e interfaces, compilación, certificación funcional/causal, liberación y reutilización de capacidad, conservación y composición. | **Completada** (10 módulos en `architecture/`, `5/5` tests Z3 + reciclaje) |
| **Fase III. Invención de la arquitectura** | `INV-09`–`INV-13` | Representación favorable a consolidación, regla de aprendizaje orientada a consolidación, ciclo integrado, estabilidad y primer prototipo completo CPRN. | **Completada** (ablación: `-32.5%` bytes, `-36.6%` tiempo verif., `20/20`) |
| **Fase IV. Demostración científica** | `INV-14`–`INV-19` | Comparativa justa contra SOTA en aprendizaje continuo y síntesis de programas (20/50/100 tareas), generalización composicional, costes totales, ataques adversariales y evaluación ciega. | **Completada** (`100/100`, ciega `50/50`, `17/17` tests; GO condicionado) |
| **Fase V. Aplicaciones reales** | `INV-20`–`INV-25` | Integración con LLMs de pesos abiertos, agentes, robótica, descubrimiento científico, automatización empresarial (Odoo) y publicación científica. | **Completada** (4 benchmarks + código Odoo + 5 figuras + manuscrito) |

---

## Estructura del repositorio

```
plasticity-recycling-networks/
├── AGENTS.md                 # Protocolo epistemológico y reglas operativas
├── HANDOFF.md                # Estado vivo, lecciones heredadas y siguientes pasos
├── README.md                 # Este archivo
├── vision/
│   ├── RESEARCH_QUESTION.md  # Pregunta central y 3 reformulaciones estructurales
│   ├── SUCCESS_CRITERIA.md   # Diseño experimental, métricas y matriz Go/No-Go
│   └── NON_GOALS.md          # Exclusiones explícitas y trampas a evitar
├── sota/
│   ├── PAPERS.md             # Revisión verificada (arXiv + OpenAlex, 2018-2026)
│   ├── PATENTS.md            # Estado de auditoría de patentes y estrategia de búsqueda
│   ├── COMPETITORS.md        # Rivales científicos y productos reales (incl. ley de Amdahl)
│   ├── NOVELTY_MATRIX.md     # Matriz de originalidad en 3 niveles y amenazas adversariales
│   └── REPRODUCTIONS/        # Reproducciones controladas de rivales (INV-00.02)
├── theory/
│   ├── DEFINITIONS.md        # Formalización matemática de CPRN y no-interferencia causal
│   ├── HYPOTHESES.md         # Hipótesis falsables (CPRN-H001 a H005)
│   ├── LIMITS.md             # Límites fundamentales (conteo, superposición, Amdahl)
│   └── proofs/               # Demostraciones formales (Lean / SymPy / Z3)
├── architecture/             # Los 10 módulos arquitectónicos de CPRN
├── research/                 # Investigaciones numeradas (INV-00, INV-01, ...)
├── benchmarks/               # Secuencias de tareas y conjuntos reservados
├── baselines/                # Implementaciones rivales con presupuesto igualado
├── experiments/              # Experimentos preregistrados
├── evaluation/               # Evaluación independiente y ciega
├── applications/             # Integraciones de Fase V
├── tests/                    # Pruebas automatizadas y controles negativos de verificación
└── publications/             # Artículos, figuras y apéndices reproducibles
```

---

## Relación con Neural Decompilation Lab

- **[Neural Decompilation Lab](../neural-decompilation-lab/):** investiga cómo descubrir, descompilar y verificar mecanismos de redes neuronales existentes.
- **CPRN:** investiga cómo convertir la consolidación certificada en un **principio de aprendizaje y recuperación de capacidad neuronal**, diseñando desde el inicio representaciones y reglas de entrenamiento favorables a la consolidación.

---

## Referencias clave de arranque

Empieza por:
1. [AGENTS.md](AGENTS.md)
2. [HANDOFF.md](HANDOFF.md)
3. [vision/RESEARCH_QUESTION.md](vision/RESEARCH_QUESTION.md)
4. [sota/NOVELTY_MATRIX.md](sota/NOVELTY_MATRIX.md)
5. [research/INV-00/README.md](research/INV-00/README.md)
