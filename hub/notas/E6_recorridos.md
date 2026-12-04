# E6. Recorridos del manifold

**Fecha:** 2026-12-03 · **Tiempo:** ~10 min (más ~2 min la primera vez para leer los recorridos del h5)

## Qué se hizo

- **Recorridos:** 40 por factor, con imágenes reales del h5. Cada recorrido varía un solo factor por todos sus valores (tono del suelo, de la pared y del objeto, escala y orientación) y fija el resto a un valor aleatorio. Son 2.120 imágenes, guardadas en `salidas/datos/recorridos_n40.npz`.
- **Modelos:** `forma_s0`, `forma_s1`, `color_s0`, `escala_orient`, `r18_forma`, `r18_simclr`, `r18_aleatorio`, `autoencoder` y `sin_entrenar`. Son 72 pares en c3, c4 y emb, con los mapas `procrustes`, `blanqueada`, `ridge` y `aleatoria`, ajustados con las anclas como en E3.
- **Medidas** (sobre el recorrido mapeado en el espacio PCA de B):
  - **fidelidad:** Spearman entre las distancias del recorrido mapeado y las del recorrido real de B con las mismas imágenes;
  - **monotonía:** Spearman entre la distancia en el factor (circular en los tonos) y la distancia en el embedding;
  - **longitud relativa** (longitud del recorrido mapeado / la del real) y **curvatura** (ángulo medio de giro entre pasos);
  - **acc_recorrido / acc_resto:** sondas de B (E2) sobre el recorrido mapeado: ¿lee bien el factor que cambia y el resto?;
  - **resto_constante:** fracción de pasos en los que la predicción del resto de factores no cambia;
  - **distancia al manifold:** distancia al vecino más cercano entre las imágenes de evaluación de B, en unidades de la distancia típica entre vecinos reales;
  - **SSIM** de lo que decodifica B, cuando B tiene decoder (los de E1 en c3 y emb, y el decoder propio del autoencoder en emb).
- Salidas: `resultados/e6_recorridos.csv`, `e6_resumen.csv`, `e6_puntos_decoder.csv`, `e6_fiabilidad_decoder.csv`; `figuras/e6_trayectorias.png`, `e6_recorrido_decodificado.png` y `e6_fiabilidad_decoder.png`.

**Cuidado al leer la tabla:** Procrustes y la rotación aleatoria son isometrías, así que la forma del recorrido mapeado es la del recorrido en A. Su monotonía, longitud, curvatura y fidelidad son las mismas, y la fidelidad de Procrustes mide solo cuánto se parecen A y B en ese recorrido. Solo la blanqueada y ridge cambian la forma.

## Resultados

Tareas distintas (14 pares), media de los 5 factores:

| Capa | Mapa | Fidelidad | acc_recorrido | acc_resto | Resto constante | Longitud relativa | Curvatura (real) | Distancia al manifold | SSIM |
|---|---|---|---|---|---|---|---|---|---|
| c3 | Procrustes | 0,50 | 0,49 | 0,53 | 0,78 | 1,65 | 85° (85°) | 2,7 | 0,39 |
| | Blanqueada | **0,59** | **0,71** | **0,74** | 0,82 | 1,85 | 92° | **1,7** | **0,62** |
| | Ridge | 0,63 | 0,70 | 0,73 | 0,84 | 1,09 | 87° | 1,4 | 0,63 |
| | Aleatoria | 0,50 | 0,10 | 0,13 | 0,72 | 1,65 | 85° | 3,4 | 0,19 |
| c4 | Procrustes | 0,26 | 0,25 | 0,32 | 0,85 | 3,3 | 88° (88°) | 16,6 | – |
| | Blanqueada | 0,25 | 0,39 | 0,48 | 0,67 | **7,7** | **97°** | 9,1 | – |
| | Ridge | 0,27 | 0,36 | 0,45 | 0,78 | 1,7 | 90° | 9,5 | – |

1. **En c3 el recorrido sobrevive al mapa blanqueado.** El factor que cambia se lee bien en el 71% de los pasos (Procrustes, 49%; azar, 10%) y el resto de factores se lee bien en el 74%. Con el mismo especialista (otra semilla) sube a 0,74 y 0,82.
2. **El precio del blanqueado es ruido.** El recorrido mapeado es más largo (×1,85 en c3, ×7,7 en c4 y ×12 en emb) y más quebrado (92-98° de giro medio frente a 85-88° en el real): el blanqueado amplifica las direcciones de poca varianza, y con ellas el ruido. Ridge, que encoge, conserva la longitud y la forma con la misma lectura. Para recorridos suaves, ridge (o un blanqueado parcial) es mejor que el blanqueado completo.
3. **Más allá de c3 el recorrido se rompe con cualquier mapa** (fidelidad ≈ 0,25 y lectura ≤ 0,4 entre tareas distintas): las capas finales de un especialista descartan los factores que no son su tarea y no queda qué recorrer.
4. **La distancia al manifold indica fiabilidad de forma moderada:** Spearman entre distancia y SSIM de −0,39 (blanqueada) a −0,43 (Procrustes) en c3, y −0,41 con la blanqueada en emb. Con la rotación aleatoria en emb, la relación desaparece (+0,18). Sirve para descartar puntos muy fuera del manifold, no como predictor fino.
5. **La monotonía real de B es moderada** (0,4-0,7): los embeddings reales tampoco recorren el factor de forma ordenada más allá de c3, así que no es un buen criterio de éxito por sí sola.

**Figura decodificada** (`e6_recorrido_decodificado.png`): el tono del cubo recorre sus 10 valores. `color_s0 → r18_simclr` (c3) con la blanqueada reproduce el recorrido casi entero y en orden. Con Procrustes la imagen se deshace. `forma_s0 → r18_simclr` con la blanqueada conserva la escena, pero se equivoca de tono en la mitad de los pasos. Hacia el decoder propio del autoencoder (emb), la blanqueada da escenas reconocibles con colores incorrectos, y Procrustes da la misma imagen rota en todos los pasos.

## Cautelas

- Las imágenes de los recorridos salen del h5 completo: ~21% puede estar entre las imágenes de entrenamiento de las CNN y el 70% entre las del autoencoder. Los modelos generalizan al 100% en evaluación, así que no debería cambiar la lectura, pero no se ha separado.
- 40 recorridos por factor y una semilla de recorridos.
