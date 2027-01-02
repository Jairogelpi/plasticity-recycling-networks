# Certified Plasticity-Recycling Networks (CPRN)

**Estado, 2027-01-02: línea cerrada como arquitectura. Se publica el resultado negativo.**

La pregunta era si una red puede convertir lo aprendido en programas certificados, liberar sus pesos y aprender más con el mismo presupuesto. **En los datos reales examinados, no compensa.** Métodos más simples hacen lo mismo o más, por menos.

➡️ **[Síntesis: cuándo compensa y cuándo no](research/SINTESIS_INV59_A_INV72.md)**

## Qué se demostró

Comprobado en Lean 4, sin `sorry`:

- Una biblioteca que corrige errores conserva lo aprendido, con cotas de etiquetas y memoria, y con ruido acotado ([INV-70](research/INV-70/REPORT.md)).
- Dos selectores encuentran la regla correcta sin conocerla de antemano, bajo supuestos explícitos ([INV-64L](research/INV-64L/REPORT.md)).

Comprobado en papel: reiniciar un bloque aislado equivale a crear otro nuevo ([INV-62](theory/inv62_reset.md)), y un certificado no puede mejorar una puntuación que solo mide predicciones ([síntesis](research/SINTESIS_INV59_A_INV72.md)).

## Qué falló

| Prueba | Resultado |
|---|---|
| Red frente a XGBoost en tres tablas reales ([INV-60](research/INV-60/REPORT.md)) | 0 de 30 victorias |
| Reciclar pesos ([INV-62](research/INV-62/REPORT.md)) | Ahorra espacio; no mejora el aprendizaje |
| Transferir programas neuronales ([INV-63](research/INV-63/REPORT.md) a [INV-69](research/INV-69/REPORT.md)) | No alcanza sus metas frente a alternativas más simples |
| Biblioteca en tres series reales ([INV-71](research/INV-71/REPORT.md)) | Entre 1,8 y 6,5 veces más coste que la mejor alternativa simple |
| Buscar un problema que la justifique ([INV-72](research/INV-72/REPORT.md)) | 0 de 6 casos |
| Reutilizar demostraciones para no volver a calcular ([INV-73](research/INV-73/REPORT.md)) | Ni una elección perfecta alcanza el acierto necesario |
| Componerlas con piezas guardadas ([INV-74](research/INV-74/REPORT.md)) | Ni un oráculo llega a la velocidad exigida |

Lista completa en el [registro de fallos](research/FAILED_EXPERIMENTS_LEDGER.md).

## Cómo comprobarlo

Con [uv](https://docs.astral.sh/uv/) instalado. Descarga unos 30 MB de datos públicos y no entrena nada:

~~~sh
git clone https://github.com/Jairogelpi/plasticity-recycling-networks.git
cd plasticity-recycling-networks
uv run reproduce_synthesis.py
~~~

Detalles y cómo enviar una revisión externa en [REPRODUCE.md](REPRODUCE.md).

## Alcance

- No dice nada de Transformers, texto, imágenes ni redes grandes.
- Los resultados son del propio proyecto. **Falta una reproducción externa.**
- El [README anterior](README_HISTORICO.md) se conserva. Sus afirmaciones de ventaja no deben citarse sin leer la [auditoría de INV-00 a INV-58](research/AUDITORIA_INV00_A_INV58.md): la mecánica se sostiene, la superioridad sobre otros métodos no.
- El [artículo de diciembre](publications/cprn_arxiv.pdf) está superado. INV-18 a INV-25 y las etapas v3 a v7 siguen sin auditar.

Reglas de trabajo en [AGENTS.md](AGENTS.md) · Estado detallado en [HANDOFF.md](HANDOFF.md) · Cómo citar en [CITATION.cff](CITATION.cff) · Licencia [MIT](LICENSE)
