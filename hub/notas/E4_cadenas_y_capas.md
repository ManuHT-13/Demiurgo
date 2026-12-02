# E4. Cadenas y detección de capas

**Fecha:** 2026-12-02 · **Tiempo:** ~6 min

## Qué se hizo

- **Detección de capas:** cuatro puntuaciones sin etiquetas para cada par (A, capa_A, B, capa_B), calculadas solo con las anclas:
  - retrieval en la mitad no usada de las anclas,
  - similitud de Procrustes (traza de los valores singulares normalizada),
  - estabilidad del mapa entre mitades (ángulo medio),
  - CKA lineal entre las dos capas.

  Se mide su correlación (Spearman) con la transferencia real de E3 y qué transferencia se consigue si para cada par de modelos se elige el par de capas con mejor puntuación.
- **Cadenas:** A→B→C frente a A→C a la misma capa (PCA a un `k` común), con Procrustes y con la blanqueada. Son 336 tríos por capa.
- Salidas: `resultados/e4_correlaciones.csv`, `e4_eleccion_de_capas.csv`, `e4_cadenas.csv`, `e4_cadenas_resumen.csv` y `figuras/e4_puntuaciones_vs_transferencia.png`.

## Detección de capas

**Cuidado con la métrica.** Con la retención relativa al techo (la de E3), el "mejor" par de capas acaba casi siempre en la c1 del receptor, porque allí el techo es bajo y retener poco es fácil. Para elegir capas se usa también el **acierto absoluto** del receptor, (acierto − azar) / (1 − azar), que es lo que importa en la práctica.

| | Procrustes | Blanqueada |
|---|---|---|
| Spearman de la mejor puntuación con la transferencia absoluta | 0,63 (CKA y similitud de Procrustes) | 0,24 |
| Transferencia eligiendo capas por la puntuación | 0,33 | 0,39 |
| Oráculo (mejor par de capas real) | 0,48 | **0,71** |
| Media al azar | 0,25 | 0,45 |
| Capas que elige la puntuación | c1→c1 en ~50 de 56 pares | c1→c1 |
| Capas del oráculo | c3→c3, c3→c2, c2→c2 | **c4→c4, c3→c3**, c2→c4 |

**Lectura.** Es el mismo mensaje que Plato's Key encontró en LLMs (mKNN picaba al 5% de profundidad y la transferencia al 22-38%): **la similitud geométrica no implica intercambiabilidad funcional.** Todas las puntuaciones sin etiquetas premian las capas tempranas, donde las redes se parecen más. La transferencia real, sobre todo con la rotación blanqueada, está en las capas medias y altas (c3-c4).

**Puerta: no se cumple del todo.** Las puntuaciones correlacionan con la transferencia de Procrustes (ρ ≈ 0,6, sobre todo entre tareas distintas: ρ ≈ 0,8), pero apenas con la de la blanqueada (ρ ≈ 0,1-0,24). Elegir capas con ellas se queda lejos del oráculo (0,39 frente a 0,71). Se documenta tal cual. Ajuste propuesto: una puntuación sin etiquetas calculada después del blanqueado (por ejemplo, retrieval en el espacio blanqueado o la correlación canónica media), en lugar de CKA o la similitud de Procrustes, que pesan por varianza.

## Cadenas

Mediana de retención de la cadena / retención directa (tríos con retención directa > 0,3):

| Capa | Procrustes | Blanqueada |
|---|---|---|
| c1 | 0,89 | 0,88 |
| c3 | 0,83 | 0,88 |
| c4 | 0,90 | 0,90 |
| emb | 0,90 | 0,80 |

- La cadena conserva el **80-90%** de lo que da el mapa directo, por debajo del 99% de Plato's Key en LLMs. Es esperable: aquí el intermediario B a menudo ha descartado el factor que C necesita (un especialista en color no construye bien la forma), y la cadena no puede recuperarlo (Ananke).
- La distancia relativa entre el vector de la cadena y el directo crece con la profundidad (0,08 en c1 → 0,84-0,97 en emb).

## Qué falló

- El primer intento de las cadenas suponía la misma dimensión para todos los modelos a la misma capa (la CNN tiene 32 en c1 y la ResNet 64). Se corrigió con un PCA a `k` común por capa.
