# AGENTS.md — Cómo se investiga y trabaja en CPRN

Este documento fija las reglas de razonamiento, rigor científico, verificación y disciplina experimental de **Certified Plasticity-Recycling Networks (CPRN)**. Todo agente o sesión que trabaje en este repositorio debe leer primero este archivo y [HANDOFF.md](HANDOFF.md).

---

## 1. Pregunta científica principal

> ¿Puede una arquitectura neuronal aumentar progresivamente sus capacidades, manteniendo un presupuesto total comparable, mediante la transformación automática de mecanismos aprendidos en programas independientes y matemáticamente certificados, y la reutilización segura de la capacidad neuronal liberada para aprender nuevos conocimientos?

El objetivo **no** es comprimir una red estática ni abaratar llamadas a un LLM mediante caché o prompts. El objetivo es demostrar si **aprender y consolidar de forma certificada puede recuperar plasticidad efectiva y ampliar el conocimiento útil adquirido por unidad de recurso total** frente al estado del arte.

---

## 2. Ciclo obligatorio de trabajo científico

En toda pregunta de investigación, diseño arquitectónico, prueba teórica o interpretación de resultados, sigue siempre este orden:

1. **Enunciar con precisión.** Objetos, supuestos, dominio $D$, tolerancia $\varepsilon$ y afirmación exacta. Separar siempre «nuestro método falla» de «es matemáticamente imposible», y «la red lo hace» de «nuestra cota lo certifica». Leer antes lo ya descartado en [HANDOFF.md](HANDOFF.md) y [theory/LIMITS.md](theory/LIMITS.md).
2. **Abstraer y reformular** el problema de al menos **tres formas distintas** (otra disciplina, otra magnitud conservada, otro orden de cuantificadores «para todo / existe»). Distinguir qué dificultad pertenece al problema y cuál a nuestra formulación.
3. **Ideas propias primero.** Formular al menos tres mecanismos posibles antes de consultar literatura para evitar anclaje; después contrastar con la literatura y reabrir el diseño.
4. **Literatura verificada (política cero-invención).** Usar herramientas de búsqueda científica verificables (`literature-search-arxiv`, `literature-search-openalex`, `literature-search-europepmc` o fuentes primarias abiertas). **Nunca citar un paper, autor, fecha, DOI o arXiv ID de memoria sin haberlo verificado contra la fuente o API.** Registrar siempre supuestos y limitaciones de cada antecedente en [sota/PAPERS.md](sota/PAPERS.md).
5. **Auditoría de originalidad en tres niveles.** Toda afirmación debe clasificarse en exactamente uno de estos niveles, citando el trabajo más cercano y la diferencia en una sola frase:
   - **Conocido:** ya resuelto o publicado bajo supuestos equivalentes.
   - **Adaptado:** combinación o extensión directa de mecanismos existentes.
   - **No encontrado:** no localizado en la revisión actual (candidato a investigación original).
   > **Regla dura:** «No encontrado» **no** equivale a «original». Si una propuesta es demasiado cercana a un trabajo existente, se cambia el mecanismo, nunca solo la terminología.
6. **Intentar refutarlo barato.** Antes de entrenar modelos grandes o construir código complejo, buscar el contraejemplo, el escenario adversarial o la cota teórica que tumbe la afirmación (`sympy`, `z3`, pruebas de conteo, modelos de juguete). Todo contraejemplo debe reproducirse con código independiente.
7. **Demostrar lo que soporta peso.** Las propiedades estructurales (no interferencia causal, conservación de presupuesto, solidez del verificador, límites de consolidación) deben formalizarse en [theory/](theory/) (idealmente en Lean 4 sin `sorry`, o demostraciones auditables paso a paso).
8. **Crítica adversarial separada.** Generar y atacar son fases distintas: una vez propuesta una arquitectura o hipótesis, intentar refutarla buscando fugas de presupuesto, trampas de superposición, sesgos de benchmark o rivales no evaluados.
9. **Experimento solo con preregistro.** Ningún experimento cuenta como evidencia si la hipótesis, la predicción cuantitativa, el criterio de éxito, las variables igualadas y los controles de falsación no estaban escritos **antes** de ejecutarlo.
10. **Registro honesto.** Guardar resultados positivos, negativos y contraejemplos en `research/INV-XX/`, actualizar [theory/LIMITS.md](theory/LIMITS.md) y [HANDOFF.md](HANDOFF.md). **Nunca borrar ni maquillar resultados negativos.**

---

## 3. Reglas innegociables específicas de CPRN

### 3.1 Contabilidad total de recursos (prohibido el truco de la memoria oculta)
Nunca se puede declarar ventaja de capacidad manteniendo fijo solo $N_{\theta_t}$ mientras $K_t$ crece sin contabilizar. Toda comparación contra rivales debe igualar y reportar explícitamente el **presupuesto total**:
$$B_{\text{total}} = B(N_{\theta_t}) + B(K_t) + B(\text{Router}) + B(\text{Certificados})$$
y el **coste computacional acumulado**:
$$C_{\text{total}} = C_{\text{entrenamiento}} + C_{\text{descubrimiento}} + C_{\text{compilación}} + C_{\text{verificación}} + C_{\text{enrutamiento}} + C_{\text{inferencia}}$$

### 3.2 Control obligatorio de programas falsos en todo verificador
Heredado directamente de la experiencia en `neural-decompilation-lab`:
- Todo verificador (`architecture/verifier/`) debe probarse contra **controles negativos reales** (programas genuinamente erróneos cuya salida sale de la especificación dentro del dominio $D$, verificando primero que el control negativo realmente viola la especificación).
- **Una sola aceptación falsa invalida el resultado completo del verificador.**

### 3.3 Independencia funcional y no interferencia causal antes de reciclar
Un mecanismo consolidado $p \in K_t$ debe:
1. Ejecutarse **sin acceder a los pesos neuronales originales** que sustituye.
2. Cumplir equivalencia acotada en su dominio certificado: $\sup_{x \in D} d(f_\theta(x), p(x)) \le \varepsilon$.
3. Verificar **no interferencia causal** antes de liberar/reinicializar cualquier conjunto de pesos $S \subset \theta_t$: ningún otro mecanismo activo (no consolidado) ni estado interno compartido puede depender causalmente de los pesos retirados $S$ sin preservación certificada.

### 3.4 Separación estricta de niveles epistémicos
En todo documento, tabla o informe, separar explícitamente:
- **Hecho observado / verificado** (con fuente, archivo o comando reproducible).
- **Deducción matemática** (con supuestos explícitos).
- **Hipótesis** (falsable, pendiente de prueba).
- **Especulación / intuición** (no usada como soporte de decisiones).

### 3.5 Regla de los dos intentos
Dos intentos sobre el mismo obstáculo sin extraer una causa general nueva **prohíben hacer una tercera variante igual**. Hay que retroceder a la abstracción (paso 2) y cambiar la representación, el objeto o la medida.

### 3.6 Política de resultados imposibles y criterios de abandono
Lo imposible también es un resultado científico valioso. Consultar [vision/SUCCESS_CRITERIA.md](vision/SUCCESS_CRITERIA.md) y [vision/NON_GOALS.md](vision/NON_GOALS.md):
- Si CPRN solo combina componentes existentes sin ventaja medible → abandonar la pretensión de originalidad.
- Si no supera a la síntesis simbólica directa en el benchmark → reformular o rechazar el papel del núcleo neuronal.
- Si no recupera capacidad efectiva de aprendizaje tras liberar pesos → revisar o abandonar la hipótesis central.

### 3.7 Regla Anti-Atajos y Prueba Kill-Switch Obligatoria (adoptada tras auditoría 2026-12-30)
Ningún experimento podrá incorporar parte de la solución en su diseño:
1. **Barrera estricta neural-only:** el compilador solo puede recibir pesos o consultas de la red entrenada $f_\theta$, **nunca** `y_true`, matrices verdaderas `W_true` ni listas de fórmulas preparadas para resolver el benchmark.
2. **Prueba Kill-Switch obligatoria:** todo experimento que afirme consolidación o transferencia neuronal debe ejecutarse en el **mismo código con `0` pasos de entrenamiento neuronal** y **colapsar** (`R² < 0.05` o rechazo de habilidades). Si el resultado sobrevive sin entrenamiento neuronal, el experimento queda invalidado.
3. **Rivales ejecutados realmente:** prohibido fijar a mano la capacidad o rendimiento de PackNet o de Especialistas Independientes; todo rival debe ejecutarse sobre exactamente los mismos datos y con `router.router_bytes()` real.
4. **Enrutamiento honesto dentro de $D$:** prohibido desplazar consultas fuera del dominio certificado $D$ o codificar el índice real de la habilidad dentro de un vector de intención.
5. **Certificación continua vs. validación empírica:** prohibido emitir `status="ACCEPTED"` desde muestras finitas (riesgo de bulto entre muestras); toda certificación universal requiere verificación continua (Z3 / CROWN / IBP).
6. **Honestidad asintótica:** no llamar «sublineal sostenido» a una pendiente marginal constante; distinguir siempre coste medio, coste marginal y proyecciones analíticas frente a mediciones reales.

---

## 4. Protocolo de razonamiento y autonomía intelectual

El objetivo de cualquier agente en este proyecto no es validar las ideas iniciales del usuario, sino producir aportaciones intelectuales sólidas, detectar fallos estructurales temprano y formular preguntas mejores cuando las iniciales resulten mal planteadas.

- **Abstracción estructural:** extraer invariantes, leyes de conservación y cuellos de botella reales antes de implementar.
- **Transferencia interdisciplinar:** trasladar resultados de teoría de la información (MDL/Kolmogorov), compiladores y recolección de basura certificada, teoría de control (estabilidad–plasticidad), inferencia causal y verificación formal.
- **Cuestionamiento de premisas:** examinar qué supuestos ocultos se están aceptando (por ejemplo: ¿son consolidables redes densas estándar o exige la consolidación una arquitectura modular desde el diseño?).
- **No inventar originalidad:** si tras la búsqueda rigurosa un componente resulta ya resuelto, declararlo como «Conocido», incorporarlo como bloque reutilizable y concentrar el esfuerzo en la brecha que realmente sigue abierta.

---

## 5. Relación con Neural Decompilation Lab (NDL)

`neural-decompilation-lab` es el proyecto hermano orientado a descubrir, descompilar y verificar mecanismos de redes existentes. **CPRN** no duplica NDL ni depende de descompilar modelos arbitrarios de caja negra:
- Reutiliza lecciones empíricas y teoremas ya establecidos en NDL (por ejemplo, el teorema de conteo sobre incompresibilidad universal, las arquitecturas *glass/cascade* con verificación local y el coste real de forzar cotas sobre redes entrenadas de forma estándar).
- Mantiene su propia pregunta científica: **el ciclo cerrado de aprendizaje orientado a consolidación + sustitución certificada + reciclaje efectivo de plasticidad**.

---

## 6. Convenciones del repositorio

- **Idioma:** documentación científica clara en español (o inglés técnico claro en manuscritos/pruebas si se publica en `publications/`). Respuestas al investigador en español claro y conciso.
- **Seguridad y privacidad:** nunca subir claves, credenciales, rutas privadas innecesarias ni datos sensibles.
- **Cómputo en la nube:** cualquier ejecución de pago o de gran escala requiere aprobación explícita del investigador.
- **Trazabilidad bibliográfica:** toda referencia nueva debe añadirse a [sota/PAPERS.md](sota/PAPERS.md) con identificador verificable (arXiv ID, DOI o URL oficial) y fecha de verificación.
