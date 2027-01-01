# INV-64L — Diseño por demostración: transferencia residual certificada y presupuesto total

Estado: PROPUESTA ABIERTA, no aprobada. Base 61fb682. No sustituye INV-46, 59–63 ni sus veredictos. Objetivo 10/10: cumplir todos los criterios de vision/SUCCESS_CRITERIA.md, no maximizar número de teoremas. La [auditoría de Lean](REPORT.md) verifica resultados parciales. La superioridad experimental queda abierta. No se autoriza GPU ni modificación de main.

## 1. Tres formulaciones del problema

1. Compilación: transformar una red en programas con contratos de sustitución, y realimentar al aprendiz con los programas, no solo archivarlos.
2. Estadística: reducir el espacio de hipótesis de una tarea nueva por información aprendida, pero cuantificar sesgo de representación, varianza y coste de rechazar transferencia.
3. Teoría de información/recursos: aumentar capacidades útiles preservadas por byte y unidad de cómputo, incluyendo el coste de adquirir información, representar contratos, verificar y actuar cuando la biblioteca no basta.

INV-62 demuestra que reiniciar un bloque con igual inicialización y estado no cambia el aprendiz. INV-63 muestra que promediar programas no supera de forma confirmatoria transferir regresiones. INV-46, 46b, 58–61 tampoco justifican pretender una ventaja general. No repetirlos cambiando únicamente constantes.

## 2. Tres mecanismos candidatos y decisión

A. Base compartida congelada + residual neuronal entrenable: permite aprender lo que la biblioteca no explica y conservar los contratos. B. Búsqueda activa de hipótesis entre programas compuestos: escoger observaciones que discriminen mecanismos y solicitar más información cuando la tarea no sea identificable. C. Reescritura certificada de un grafo funcional con transacciones y presupuesto global: reutilizar subprogramas sin modificar las funciones antiguas; contabilidad del coste de certificar cada transformación.

Construcción candidata: A+C, con B como variante solo donde existe un oráculo de consultas permitido. No afirmar originalidad por combinación. Hipótesis diferencial: extraer funciones de redes entrenadas, convertirlas en variables del nuevo aprendiz y entrenar un residual sobre una representación adaptada al problema, con rechazo explícito cuando no hay información para justificar la transferencia. La biblioteca debe almacenar funciones distintas, no únicamente la media de donantes. El residual nunca recibe fórmulas del generador ni etiquetas antiguas no disponibles para rivales.

## 3. Especificación constructiva

Estado S=(P,G,Theta,R,C,L): programas tipados P, DAG G, parámetros activos Theta, router R, certificados C, libro de costes L. Cada programa tiene dominio D, semántica ejecutable, referencia original anclada y tolerancia. Una tarea dispone de una representación Phi_P(x) calculada mediante programas certificados y observables brutos permitidos. Candidato nuevo: g_a(Phi_P(x))+r_theta(x,Phi_P(x)). Elegir estructuras, coeficientes y residual únicamente en adquisición/validación; el compilador solo consulta la red o sus pesos (barrera neural-only). Entrenar sin reutilización es rival y fallback. Las referencias, escalas, rutas, certificados, testigos y metadatos se pagan, no se excluye el coste del fallback ni los candidatos fallidos. Se mide el coste transitorio máximo además del persistente.

Transacción: (1) construir candidato, (2) verificar dominio/contrato directo al original, (3) verificar cada consumidor y no interferencia, (4) comprobar recursos y aceptación estadística por separado, (5) commit atómico o rollback de TODO el estado. Extraer un programa fiel no implica que la predicción sea correcta. El rechazo no puede marcar una tarea como resuelta.

## 4. Teorema objetivo de transferencia (modelo restringido, deducción analítica por verificar en Lean)

Sea tarea lineal y distribución de test isotrópica E[xx^T]=I. U tiene r columnas ortonormales (representación extraída); w=Ua+v con U^Tv=0. En un diseño balanceado de n observaciones X^TX=nI, ruido centrado e independiente con covarianza sigma²I. Estimador sin restricciones: w_hat=X^Ty/n. Estimador restringido: U U^T w_hat. Entonces riesgo excedente esperado del restringido = ||v||² + sigma² r/n; del libre = sigma² d/n. Derivación: la diferencia al vector verdad separa componentes ortogonales, el estimador de coeficientes tiene covarianza sigma² I/n y la traza de la proyección vale r. La transferencia beneficia si y solo si n||v||² < sigma²(d-r). La ganancia a n fijo es sigma²(d-r)/n-||v||². No es una ley general de aprendizaje ni un resultado original; es un modelo de diagnóstico. n>=d para este diseño. No demuestra el régimen few-shot n<d. El teorema estadístico completo debe formalizarse incluyendo derivación de covarianza, esperanza y ortogonalidad, no asumir la fórmula de riesgo como axioma.

Siguiente teorema exigente: construir Phi desde programas certificados, acotar su error de representación frente a la tarea objetivo sin conocer w, incluir el precio de estimar/rechazar transferencia y obtener garantía no vacía de mejora frente a rivales con mismo acceso. Si para conocer v se requiere entrenar todo el rival o usar test, el beneficio puede desaparecer. No se aprobará tal teorema como solución diferencial. Para funciones no lineales, probar/medir complejidad de la clase y error de aproximación, no sustituirlos por una dimensión latente supuesta.

## 5. Contraejemplo reproducible, no confirmatorio

Dos funciones aprendidas linealmente independientes sobre GF(2)^4 permiten identificar cuatro tareas de su span con dos consultas, en lugar de cuatro consultas para la familia de todas las paridades. Pero cada firma observada en dos consultas corresponde también a tres funciones fuera del span. Inferir pertenencia desde las mismas etiquetas no puede garantizarse. El script de esta rama enumera los 16 casos. Esto invalida cualquier afirmación universal de seguridad de transferencia a partir de dos etiquetas. Una certificación de la red original requiere acceso a ella o evidencia adicional: el coste debe contarse. Un rival que recibe la misma base puede usar las mismas consultas; no se atribuye esa ganancia a CPRN. Se trata de un control lógico, no de un benchmark confirmatorio de la arquitectura.

## 6. Puertas vinculantes (no se compensan con puntuaciones)

G0: enunciados ejecutables y cuantificadores explícitos, no axiomas del resultado ni supuestos de oracle. Lean sin sorry/admit/axiomas propios, auditoría de print axioms, pruebas de cómputo del comprobador y correspondencia con código de producción.
G1: conservación de contratos para todas las entradas certificadas, sustitución independiente, no interferencia y rollback, incluso después de múltiples commits. Cotas de redondeos y estados compartidos o exclusión explícita.
G2: teorema de aprendizaje útil: cota no trivial sobre muestras, coste y error incluyendo error de representación estimado y coste de selección. Una hipótesis de pertenencia al span debe justificarse o abonarse la incertidumbre. Demostración adversarial de límites.
G3: teorema de recursos: contabilidad completa por transición, RAM pico, errores acumulados y ahorro neto frente a un rival fijo con acceso equivalente. No asumir que CPRN consume menos como premisa de la conclusión.
G4: prueba causal preregistrada con nuevas familias, contra transferencia directa fuerte, síntesis directa, destilación, aprendizaje continuo, especialistas y biblioteca sin reinyección. Separar conservación de fidelidad de generalización. La arquitectura debe mejorar frente a la copia exacta sin reinyección.
G5: criterios del proyecto: >=2x tareas útiles a igual presupuesto total de memoria y cómputo respecto al mejor rival real; >=50% menos datos/FLOPs en aprendizaje futuro y >=30% menos tiempo, sin degrade de contratos y con IC95 por familia. No eximir rivales que no certifican el modelo original de la comparación de utilidad; comparar aparte servicio con contrato. Metas de excelencia aspiracionales, a validar y congelar antes de test ciego. No cambiar el objetivo original. Si no alcanza, PARCIAL/FALSIFICADO/INDETERMINADO; no sumar teoremas triviales para declarar victoria.
G6: escalabilidad, modelos profundos, agentes reales y reproducción por dos equipos independientes conforme al plan maestro. Lean no sustituye evidencia empírica. No escalar antes de G0–G4.

## 7. Originalidad y referencias verificadas (2027-01-01)

- Conocido: ELLA, Ruvolo/Eaton, https://www.seas.upenn.edu/~eeaton/papers/Ruvolo2013ELLA.pdf ; base compartida y transferencia en aprendizaje continuo. No demuestra aquí equivalencia a una red retirada.
- Conocido: https://proceedings.mlr.press/v139/tripuraneni21a.html ; garantías de metaaprendizaje de representación lineal, tareas relacionadas/diversas. Nuestra cota restringida no es avance sobre ello.
- Conocido: DreamCoder https://arxiv.org/abs/2006.08381 ; biblioteca y política neural de búsqueda se mejoran mutuamente, con tareas de síntesis y DSL. Reinyección de una biblioteca no es novedosa por sí misma.
- Conocido: https://www.nature.com/articles/s41586-024-07711-7 ; continual backprop mantiene plasticidad mediante reinicialización de unidades en escenarios estudiados; no extrapolar universalmente.
- Adaptado: residual sobre funciones extraídas, reemplazo con contratos y optimización de costes. No localizado en esta revisión breve: una garantía conjunta constructiva de transferencia útil, extracción certificada, reutilización de recursos y mejora competitiva bajo acceso y costes iguales. No afirmar originalidad hasta revisión más amplia.

## 8. Próxima acción

Ya se verificaron la obstrucción observacional y una versión finita del modelo estadístico. Ya se selecciona una red sin conocer su índice en la familia de umbrales, con abstención, coste de etiquetas y cota de riesgo sobre una población finita. Falta descubrir la familia, aprender una representación y demostrar ventaja neta a igual acceso incluyendo sus costes. No se declara resuelto INV-64L hasta G0–G4. Este documento es una especificación de diseño, no preregistro confirmado ni prueba ejecutada.
