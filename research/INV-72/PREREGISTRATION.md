# INV-72 · ¿Hay un problema real que justifique seguir con CPRN? (Preregistro)

**Estado: sellado el 2027-01-02 antes de leer ninguna respuesta real.** Encargo del investigador: buscar el problema antes que la arquitectura. Cómputo en Google Cloud autorizado por él. Huellas en [SEAL.sha256](SEAL.sha256).

## Pregunta

Solo se seguiría con CPRN en un caso que cumpla **las cuatro** condiciones:

- **a.** La respuesta correcta no llega gratis después.
- **b.** La regla es estable y no se conoce de antemano.
- **c.** Un error silencioso sale caro.
- **d.** Tabla, modelo lineal, árboles y síntesis simbólica directa fallan de verdad, y una red no.

Las tres primeras se juzgan por el uso del problema y quedan fijadas aquí. La cuarta se mide.

## Paneles

Ninguno aparece antes en el repositorio. Solo se han mirado entradas, tamaños y nombres de columnas.

| Panel | Origen | a | b | c | Motivo |
|---|---|---|---|---|---|
| `sarcos`: par motor 1 de un brazo robótico | real | no | sí | sí | El robot mide su propio par |
| `red_electrica`: margen de estabilidad | simulado | sí | no | sí | Las ecuaciones son conocidas: se pueden resolver |
| `central`: potencia de ciclo combinado | real | no | sí | no | La planta mide su potencia |
| `nox`: emisiones de una turbina | real | sí | no | sí | La turbina cambia entre años |
| `superconductor`: temperatura crítica | real | sí | sí | sí | Comprobarla exige sintetizar el material |
| `proteina`: error de una estructura predicha | real | sí | sí | sí | Comprobarlo exige resolver la estructura |

Son juicios míos y discutibles. Por eso `d` se publica para los seis.

**Aviso sobre SARCOS:** 4.428 de las 4.449 filas de su test oficial están repetidas en el entrenamiento. No se usa ese archivo. Los pares 2 a 7 quedan reservados sin leer.

## Medida de d

- **Partición:** 30 % test. `sarcos` y `nox`, por tiempo, con el futuro como test. El resto, por grupos que nunca se cruzan: misma composición de elementos en `superconductor`, entradas idénticas en `central` y `proteina`.
- **Ajuste:** hasta 6.400 filas, y 1.600 de validación para elegir configuración. Después se reajusta con todo. Diez semillas.
- **Red:** dos capas de 64 o 128 neuronas. Sin límite de memoria para nadie: si la red no gana así, no hay caso.
- **Rivales:** vecinos más próximos (tabla), regresión lineal, cuadrática, XGBoost y selección voraz de hasta 200 términos entre monomios, senos, cosenos y sus productos (simbólica; con 81 variables, solo grado 2).
- **`d` se cumple** si el error medio (RMSE) de la red es al menos un 10 % menor que el del mejor rival y gana en 8 de 10 semillas.

## Controles que invalidan

1. Panel sintético donde la red debe cumplir `d` y otro donde no debe. Ya se ejecutaron para poner a punto el programa y se distinguen; se repiten en la ejecución final.
2. **Cero pasos, recalibrado.** El umbral fijo de R² 0,05 saltaba por azar. Ahora se generan 100 redes sin entrenar por semilla: su mediana debe quedar bajo 0,05 y la red entrenada debe superar a **las 100**.
3. Ningún grupo compartido entre ajuste, validación y test, y orden temporal respetado.
4. El auditor relee las respuestas por nombre de columna y recalcula los errores desde las predicciones.

## Predicción

`d` se cumplirá en `red_electrica` (70 %) y `sarcos` (60 %), y fallará donde ganan los árboles: `superconductor`, `proteina`, `central` y `nox`. **Ningún caso cumplirá las cuatro condiciones (85 %).**

## Decisión

| Resultado | Qué se hace |
|---|---|
| Algún caso cumple a, b, c y d | Nuevo preregistro para una única prueba decisiva de CPRN en ese caso |
| Ninguno | Se publica el resultado negativo y se cierra CPRN como arquitectura. No se buscan más paneles hasta encontrar uno favorable |

Seis paneles no demuestran que no exista ningún caso. Fijan cuándo se deja de buscar.
