# E3. Alineación emparejada

**Fecha:** 2026-12-02 · **Tiempo:** ~22 min (8 modelos, 56 pares, 25 pares de capas, 6 mapas) + 12 min de decoders

## Qué se hizo

Para cada par de modelos (A → B) y de capas: PCA a `k = min(d_A, d_B)` ajustada con las anclas (8.956 imágenes), un mapa ajustado con las anclas y la evaluación en 9.017 imágenes distintas.

- **Mapas:** `procrustes` (rotación con escala global, como Plato's Key), `blanqueada` (rotación entre los espacios PCA blanqueados), `ridge`, `mlp` (solo a la misma profundidad) y los controles `aleatoria` (rotación aleatoria con la misma escala) y `barajada` (Procrustes con anclas desemparejadas).
- **Transferencia:** la sonda de B (de E2) aplicada a `map(z_A)` y comparada con la sonda de B sobre `z_B` (techo). **Retención** = (acierto − azar) / (techo − azar), en los factores que B tiene como objetivo (en los no supervisados, los 6).
- **Retrieval top-1 sin etiquetas:** ¿el vecino de `map(z_A(x))` entre 2.000 `z_B` es `z_B(x)`?
- **Decoder:** `decoder_B(map(z_A))` frente a `x`, con SSIM y el juez compuesto.
- **Estabilidad:** ángulo medio entre las rotaciones ajustadas con cada mitad de las anclas.
- Salidas: `resultados/transferencia_por_capa_y_par.csv`, `e3_resumen_*.csv`, `figuras/e3_transferencia_por_profundidad.png`, `e3_mapas_de_calor.png` y `e3_decoder_traducido.png`.

## Puerta: se cumple

- **Pares reales frente a controles:** retención media de Procrustes 0,40 a la misma profundidad, frente a 0,004 (aleatoria) y 0,001 (barajada). Retrieval de 0,12 frente a 0,001.
- **Referencia positiva:** dos semillas del mismo especialista alinean en c3 a 0,94 con Procrustes y a 0,99 con la blanqueada, y a 1,00 en c4/emb.
- **¿Demasiado bueno?** En las capas finales colapsadas con la misma tarea, la retención es 1,00. No parece fuga: los controles se quedan en ~0,1-0,2 (4 clusters, sin pares sale casi azar), las anclas y la evaluación no se solapan, y en las capas finales con tareas distintas sale 0,00 con Procrustes. Es lo esperable: 4 clusters de forma se emparejan bien con una rotación si se dan las parejas.

## Resultado principal: se confirma el piloto, ahora a escala

Retención a la misma profundidad (media por categoría de par):

| Categoría | Capa | Procrustes | Blanqueada | Ridge | MLP |
|---|---|---|---|---|---|
| Tareas distintas (22 pares) | c3 | 0,22 | **0,56** | 0,56 | 0,81 |
| | c4 | **0,02** | **0,52** | 0,36 | 0,74 |
| No supervisado → especialista | c3 | 0,40 | 0,74 | 0,75 | 0,93 |
| | c4 | 0,31 | 0,76 | 0,76 | 0,95 |
| Misma tarea, otra arquitectura (CNN ↔ ResNet) | c3 | 0,69 | **0,97** | 0,97 | 1,00 |
| Misma tarea, otra semilla | c3 | 0,94 | 0,99 | 0,99 | 1,00 |

1. **La rotación de Plato's Key infravalora mucho lo que comparten dos redes de visión.** Entre especialistas de tareas distintas en c4, Procrustes transfiere el 2% y la rotación blanqueada el 52%. Sigue siendo una rotación cerrada (una SVD), solo que tras blanquear.
2. **Blanqueada ≥ ridge en casi todo**, con muchos menos grados de libertad. Coincide con el piloto en CPU.
3. **La MLP es el mejor mapa** (0,74-0,95): queda información no lineal que ningún mapa lineal recupera. A diferencia de Plato's Key, donde otros mapas "rara vez mejoran la rotación".
4. **Entre arquitecturas distintas (CNN ↔ ResNet) con la misma tarea**, la blanqueada llega a 0,97 en c3, mientras que Procrustes se queda en 0,69.
5. **Decoder:** traduciendo la c3 de cualquier modelo a `r18_simclr` y decodificando, el SSIM medio con la imagen real es 0,57-0,72 con la blanqueada, 0,31-0,52 con Procrustes y 0,17 con la aleatoria (techo: 0,79). El juez lee el suelo en la imagen decodificada al 82% con la blanqueada y al 39% con Procrustes. Visualmente, la blanqueada reconstruye casi la imagen original y Procrustes la deshace (`e3_decoder_traducido.png`).
6. **Retrieval sin etiquetas** cae con la profundidad (c1 0,95 → emb 0,03 con la blanqueada), porque las capas finales colapsan imágenes distintas al mismo punto.

## Comparación con el piloto (mini CNN en CPU, suelo → pared)

En el piloto: sonda del donante 1,00, Procrustes 0,34, blanqueada 0,94 (block3). Casos análogos aquí (donante que contiene un factor que no es su tarea):

| Donante → receptor (factor) | Capa | Sonda A | Procrustes | Blanqueada | Ridge | MLP | Aleatoria |
|---|---|---|---|---|---|---|---|
| escala_orient → forma_s0 (shape) | c3 | 0,98 | 0,67 | **0,93** | 0,93 | 0,99 | 0,26 |
| | c4 | 0,81 | 0,25 | **0,81** | 0,69 | 0,99 | 0,25 |
| forma_s0 → escala_orient (orientation) | c3 | 0,94 | 0,53 | **0,79** | 0,79 | 0,96 | 0,07 |
| | c4 | 0,54 | 0,09 | **0,74** | 0,35 | 0,88 | 0,06 |
| r18_forma → color_s0 (object_hue) | c4 | 0,57 | 0,11 | **0,63** | 0,53 | 0,93 | 0,10 |
| forma_s0 → color_s0 (object_hue) | c3 | 0,84 | 0,24 | **0,66** | 0,69 | 0,90 | 0,09 |
| color_s0 → forma_s0 (shape) | c4 | 0,66 | 0,31 | 0,70 | 0,61 | **0,92** | 0,28 |

- **Se reproduce:** Procrustes cae al azar en c4 mientras la blanqueada conserva 0,63-0,81, también entre CNN y ResNet.
- **Diferencias:** la blanqueada no siempre alcanza la sonda del donante (0,66 frente a 0,84 en forma → color); ridge empata con ella en c3; y la MLP supera a veces la sonda lineal del donante (0,92 frente a 0,66), así que la sonda lineal no es cota superior: parte de la información está codificada de forma no lineal.

## Cautelas

- La "transferencia" es una sonda lineal sobre embeddings promediados, no un stitching real dentro de la red receptora (como en el piloto). Mide si el mapa deja la información donde la receptora la puede leer linealmente.
- La MLP solo se calculó a la misma profundidad. En las medias globales sale favorecida; comparar siempre a la misma profundidad.
- Faltan los controles de red sin entrenar y autoencoder (no se entrenaron).
- La estabilidad entre mitades sale igual para todos los mapas porque se calcula una vez por par de capas, sobre Procrustes.
