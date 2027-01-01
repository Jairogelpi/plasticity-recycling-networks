# INV-46b — Decisiones de implementación (escritas antes de la ejecución confirmatoria)

El preregistro no se modifica. Aquí queda lo que dejaba abierto y lo observado en desarrollo.

- `H1`: flujo de `INV-46` a `16 KiB`, sin pista. `H3`: 20 familias × 48 (960 habilidades), mismo presupuesto de `8 KiB`. Control: 240 familias distintas, una habilidad cada una.
- "Mejor rival certificado" se elige por semilla entre (a), (b) y (d). (d) no lleva certificado, pero el preregistro lo incluye.
- Qué se guarda en `8 KiB` lo decide la misma regla para todos los brazos: primero los grupos con menos bytes por habilidad.
- La falsación usa la ganancia media frente al reenlace (`< 5 %`) y prevalece sobre los demás criterios.
- El Ciclo 2 también reenlaza lo que no abstrae: dispone de todo lo que tiene el rival.
- El rival latente es optimista a propósito (pesos en coma flotante contados como INT8 y tamaño elegido con el test). Solo da contexto.

## Desarrollo (semillas 42–51 y 101–110)

- Dos intentos: configuración inicial y seis variantes de agrupación. Todas quedan entre `+0,8 %` y `+1,9 %`. Se congela la inicial.
- Certificador con 8 veces más divisiones (semillas 42–51), en ambos brazos: `297,5` y `299,1` tareas, frente a `295,9` y `301,3`. No cambia la conclusión; se mantiene el original.
- **El supuesto "todas llegan crudas" del preregistro es falso:** dentro de cada agente ya se reutiliza, y solo llega cruda en torno al `11 %`.
- El `71 %` de los reenlaces rechazados (semillas 42–47) tiene un contraejemplo concreto: las funciones difieren más de lo permitido.
- **Predicción antes de ejecutar:** `H2` será `FALSIFICADO`.
