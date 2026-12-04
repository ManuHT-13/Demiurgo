# Piloto en CelebA con la red sin entrenar

**Fecha:** 2026-12-03 · **Tiempo:** ~35 min (2 min de datos, 11 min de entrenamiento, ~15 min de sondas y transferencia) · **Config:** `config_celeba.yaml`, salidas en `salidas_celeba/`

## Respuesta corta

**En CelebA los modelos entrenados sí se separan del control, al revés que en 3D Shapes.** Como donantes hacia un especialista, los entrenados en otra tarea ganan a la red sin entrenar en los 25 casos (receptor × capa) con Procrustes y en 19 de 25 con la blanqueada. En el stitching real ganan en 15 de 15 con Procrustes y en 13 de 15 con la blanqueada. La separación está sobre todo en Procrustes: los entrenados comparten sus direcciones de mayor varianza y la red sin entrenar no.

**Pero parte de esa separación son atributos correlacionados.** En c4, lo que Procrustes transfiere entre especialistas casi coincide con lo que se predice solo con las etiquetas de la tarea del donante (0,30 frente a 0,26; Spearman 0,70 entre pares). En c3 sí hay un exceso que las etiquetas no explican: 0,46 frente a 0,29, mayor en 16 de 18 pares.

## Montaje

- **Datos:** espejo de HF `tpremoli/CelebA-attrs` (CelebA a 128×128, particiones oficiales), reducido a 64×64. Entrenamiento: 54.257 caras (un tercio de la partición oficial). Anclas: 10.000 de la validación. Evaluación: las 9.962 restantes.
- **Modelos:** la misma CNN que en 3D Shapes, con una salida logística por atributo (BCE con pesos para los atributos raros) y 5 épocas (2,2 min cada una).

| Modelo | Atributos | Acierto balanceado en evaluación |
|---|---|---|
| `pelo_s0`, `pelo_s1` | negro, rubio, castaño, canoso, flequillo, ondulado | 0,75-0,93 |
| `boca` | sonríe, boca entreabierta, pómulos altos | 0,86-0,91 |
| `genero_edad` | hombre, joven | 0,96 / 0,79 |
| `accesorios` | gafas, sombrero | 0,96 / 0,92 |
| `sin_entrenar` | (pesos iniciales) | – |

- **Medidas:**
  - acierto balanceado (los atributos están desequilibrados);
  - retención = (acierto − 0,5)/(techo − 0,5), sobre los atributos del receptor;
  - mapas: Procrustes, blanqueada, ridge y rotación aleatoria, con sondas y con stitching real (c2-c4);
  - **contenido del donante:** la sonda del propio donante para los atributos del receptor;
  - **solo etiquetas:** una regresión logística que predice el atributo del receptor con las etiquetas de la tarea del donante. Mide cuánto podría pasar solo por correlación entre atributos (p. ej., hombre → canoso).
- Salidas: `resultados/contenido_por_capa.csv`, `control_etiquetas.csv`, `transferencia_sondas.csv`, `transferencia_stitching.csv`, `resumen_*.csv` y `figuras/celeba_transferencia.png`.

## Resultados

Medias por categoría (tareas distintas: 18 pares; sin entrenar → especialista: 5 pares):

| | Contenido del donante | Solo etiquetas | Procrustes | Blanqueada | Stitching: Procrustes | Stitching: blanqueada |
|---|---|---|---|---|---|---|
| Tareas distintas, c3 | 0,72 | 0,29 | **0,46** | 0,63 | **0,37** | **0,56** |
| Sin entrenar, c3 | 0,58 | – | 0,13 | 0,50 | 0,16 | 0,43 |
| Tareas distintas, c4 | 0,61 | 0,26 | **0,30** | 0,58 | **0,23** | **0,46** |
| Sin entrenar, c4 | 0,65 | – | 0,09 | 0,57 | 0,05 | 0,34 |
| Misma tarea, otra semilla, c3 | 1,00 | – | 0,92 | 0,98 | 1,01 | 0,99 |

Controles (rotación aleatoria): |retención| ≤ 0,06, salvo con la misma tarea (2 pares): 0,12 en c2 con sondas y 0,11 en c4 con stitching.

1. **La blanqueada sigue al contenido del donante.** Transfiere casi todo lo que el donante tiene (0,58 de 0,61 en c4), venga de una red entrenada o no. Donde la red sin entrenar tiene más contenido (receptores de pelo en c4 y emb: 0,70 frente a 0,55), también transfiere más.
2. **Procrustes separa a los entrenados del control:** 0,30 frente a 0,09 en c4 y 0,46 frente a 0,13 en c3, con un contenido parecido. Las redes entrenadas con caras ponen información útil en direcciones de mucha varianza comunes; la red sin entrenar no.
3. **Pero en las capas profundas esa ventaja es casi toda correlación entre atributos.** En c4, Procrustes ≈ solo etiquetas (+0,04 de media; supera al control en 11 de 18 pares). Por ejemplo, `genero_edad → pelo` da 0,44 con Procrustes y 0,45 con las etiquetas, porque "hombre" predice canoso y flequillo. En c3 el exceso es de +0,17 (16 de 18 pares): ahí hay estructura compartida más allá de las etiquetas.
4. **El stitching real confirma el orden:** entre tareas distintas, la blanqueada da 0,56 en c3 y 0,46 en c4, frente a 0,43 y 0,34 desde la red sin entrenar.

## Comparación con 3D Shapes (c4, donante → especialista)

| | 3D Shapes: otra tarea | 3D Shapes: sin entrenar | CelebA: otra tarea | CelebA: sin entrenar |
|---|---|---|---|---|
| Procrustes (sondas) | 0,02 | **0,19** | **0,30** | 0,09 |
| Blanqueada (sondas) | 0,50 | **0,72** | 0,58 | 0,57 |
| Stitching: Procrustes | 0,01 | 0,05 | **0,23** | 0,05 |
| Stitching: blanqueada | 0,24 | **0,45** | **0,46** | 0,34 |

**Lectura.** En 3D Shapes los factores son independientes por construcción. Cada especialista descarta lo que no es su tarea y no hay nada que compartir más allá de la información bruta, que la red sin entrenar conserva mejor. En CelebA las tareas están correlacionadas y las imágenes comparten estructura (cara, pose, iluminación). Los especialistas convergen en direcciones de mucha varianza que la red sin entrenar no tiene. **Una parte de esa convergencia se explica por los atributos correlacionados** (sobre todo en las capas profundas) y otra no (capa media). Hay, por tanto, una segunda historia, pero más pequeña de lo que parece a primera vista.

## Cautelas

- **Piloto pequeño:**
  - una sola red sin entrenar (5 pares);
  - una semilla por especialista, salvo pelo;
  - un tercio del entrenamiento oficial y 5 épocas.
- **El control "solo etiquetas" es lineal** sobre las etiquetas binarias del donante: no cuenta interacciones, así que puede quedarse algo corto.
- **El espejo de HF es de terceros:** las imágenes son de 128×128, pero no se ha comprobado qué recorte usaron. Las frecuencias de los atributos coinciden con las conocidas de CelebA (hombre 0,42, joven 0,78).
- **Comparar con 3D Shapes mezcla** conjunto de datos, número de clases y métrica (acierto balanceado frente a acierto).
- **El disco C: está al 100%** (3,4 GB libres). La extracción del último modelo falló una vez por falta de espacio y se repitió; los resultados no se vieron afectados.

## Repetición con más semillas

**Config:** `config_celeba_semillas.yaml`, salidas en `salidas_celeba_semillas/` (copia los modelos del piloto y añade `boca_s1`, `genero_edad_s1`, `accesorios_s1`, `sin_entrenar_s1` y `sin_entrenar_s2`). **Tiempo:** 13 min. Intervalos con `python celeba_intervalos.py salidas_celeba_semillas` (bootstrap sobre pares; algo optimistas, porque los pares comparten receptores y donantes), guardados en `resultados/intervalos.txt`.

Ahora hay 48 pares entre tareas distintas, 24 desde una red sin entrenar (3 redes × 8 receptores) y 8 de la misma tarea con otra semilla.

| Sondas | Contenido del donante | Solo etiquetas | Procrustes | Blanqueada |
|---|---|---|---|---|
| Tareas distintas, c3 | 0,71 [0,69, 0,74] | 0,27 [0,23, 0,32] | **0,45 [0,41, 0,48]** | 0,62 [0,59, 0,64] |
| Sin entrenar, c3 | 0,57 [0,54, 0,60] | – | 0,15 [0,11, 0,19] | 0,48 [0,45, 0,51] |
| Tareas distintas, c4 | 0,60 [0,56, 0,64] | 0,25 [0,21, 0,29] | **0,28 [0,24, 0,32]** | 0,57 [0,54, 0,61] |
| Sin entrenar, c4 | 0,63 [0,60, 0,65] | – | 0,09 [0,08, 0,11] | 0,57 [0,56, 0,58] |

| Stitching real | Procrustes | Blanqueada |
|---|---|---|
| Tareas distintas, c3 | **0,38 [0,33, 0,43]** | **0,57 [0,53, 0,61]** |
| Sin entrenar, c3 | 0,16 [0,11, 0,21] | 0,45 [0,42, 0,49] |
| Tareas distintas, c4 | **0,23 [0,19, 0,28]** | **0,45 [0,41, 0,50]** |
| Sin entrenar, c4 | 0,03 [0,02, 0,04] | 0,34 [0,28, 0,41] |

1. **Todo se sostiene.** Las medias apenas se mueven respecto al piloto y las tres redes sin entrenar dan casi lo mismo (Procrustes en c4: 0,08, 0,10 y 0,09).
2. **Los entrenados ganan al control con Procrustes en 118 de 120 comparaciones** (receptor × capa × red sin entrenar) con sondas y en 71 de 72 con stitching. Con la blanqueada: 95 de 120 y 64 de 72. Pero en c4 con sondas la blanqueada empata (0,57 y 0,57): ahí solo cuenta el contenido.
3. **El exceso de Procrustes sobre solo etiquetas se confirma en c3 y no en c4:**
   - c3: +0,17 [0,14, 0,21], positivo en 44 de 48 pares;
   - c4: +0,03 [−0,01, 0,06], positivo en 31 de 48.
4. La fila "misma tarea" de solo etiquetas pasa de 1 porque las etiquetas de la propia tarea predicen sus atributos mejor que la propia red. No tiene interpretación y no se usa.

## Siguientes pasos

1. ~~2-3 redes sin entrenar y una segunda semilla de cada especialista~~ (hecho, arriba).
2. Medir el exceso sobre las etiquetas con una puntuación que no dependa de la sonda, por ejemplo la transferencia de Procrustes tras quitar del receptor las direcciones que predicen las etiquetas del donante.
3. Un autoencoder en CelebA como segundo control.
