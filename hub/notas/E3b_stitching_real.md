# E3b. Stitching real dentro de la red

**Fecha:** 2026-12-02 · **Tiempo:** 3,3 min

## Por qué

E3 mide la transferencia con una sonda lineal sobre embeddings promediados: dice si la información es legible, no si la red receptora la usa. El piloto cosía de verdad, y aquí se repite ese montaje con el zoo completo.

## Qué se hizo

- Las activaciones **espaciales** del donante tras la capa (c2 16×16, c3 8×8, c4 4×4, iguales en la CNN y en la ResNet) se mapean posición a posición (convolución 1×1) a las de la receptora. La receptora **sigue su propio pase** hasta su cabeza.
- Receptoras con cabeza propia: `forma_s0`, `color_s0`, `escala_orient` y `r18_forma` (cabeza `fc` de su checkpoint). Donantes: los 8 modelos.
- Mapas del piloto (`src/demiurgo/analysis/stitching.py`): `procrustes`, `whitened` (blanqueada), `affine` (ridge) y `random`. Control `barajada`: Procrustes con las filas barajadas entre imágenes **y posiciones**. Barajar solo las imágenes conserva la correspondencia de posiciones y daba 0,70 en la prueba, el mismo efecto que el piloto había señalado.
- Ajuste con 2.000 anclas (todas sus posiciones) y evaluación en 2.000 imágenes de evaluación. Métrica: acierto de la cabeza de la receptora en su factor. La receptora cosida consigo misma da 1,00 en todas las capas.
- Salidas: `resultados/e3b_stitching.csv`, `e3b_stitching_resumen.csv` y `figuras/e3b_stitching_por_profundidad.png`.

## Resultados (retención; 0 = azar, 1 = receptora intacta)

| Categoría | Capa | Procrustes | Blanqueada | Afín | Aleatoria | Barajada |
|---|---|---|---|---|---|---|
| Misma tarea (incluye CNN ↔ ResNet) | c2 | 0,75 | **0,92** | 0,85 | 0,03 | 0,00 |
| | c3 | 0,59 | **0,80** | 0,68 | −0,01 | 0,00 |
| | c4 | 0,77 | **0,99** | 1,00 | −0,01 | −0,01 |
| Tareas distintas | c2 | 0,29 | **0,62** | 0,50 | 0,00 | 0,00 |
| | c3 | 0,05 | **0,27** | 0,14 | −0,01 | −0,01 |
| | c4 | 0,01 | **0,24** | 0,17 | −0,01 | 0,00 |
| SimCLR → especialista | c2 | 0,35 | **0,65** | 0,54 | −0,01 | −0,01 |
| | c3 | 0,23 | **0,48** | 0,30 | 0,00 | −0,01 |
| | c4 | 0,23 | 0,53 | 0,54 | −0,03 | 0,02 |
| Etiquetas aleatorias → especialista | c3 | 0,08 | **0,20** | 0,10 | −0,01 | 0,00 |

1. **Se confirma dentro de la red:** la rotación blanqueada gana a Procrustes en todas las capas y categorías, y a la afín en casi todas. Los controles dan 0.
2. **Entre tareas distintas en c4**, Procrustes cae a 0,01 y la blanqueada mantiene 0,24.
3. **Las cifras son más bajas que con sondas** (E3: 0,52 entre tareas distintas en c4). Coser es más exigente: la receptora tiene que leer la información con su propia red, que está especializada, y no con una sonda entrenada para ese factor.
4. **Entre arquitecturas con la misma tarea** se cose casi perfecto en c4 (0,99), con mapas cerrados de una SVD.
