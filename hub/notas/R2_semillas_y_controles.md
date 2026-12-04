# Ronda 2. Semillas y controles (E1-E3b)

**Fecha:** 2026-12-03 · **Config:** `config_ronda2.yaml` (la de ayer más los modelos nuevos, con las mismas salidas; los resultados van con otro nombre) · **Tiempo:** 11 min E1, 2 min E2, 8 min E3, 13 min E3b

## Qué se hizo

- **Semillas:** `forma_s2`, `color_s2`, `escala_orient_s1` y `escala_orient_s2` (2,6 min cada uno, 100% en su factor). Ya hay tres semillas de cada especialista CNN, que forman tres "zoos" independientes: {forma, color, escala_orient} con la semilla 0, 1 y 2.
- **Controles:**
  - `sin_entrenar`: la CNN con pesos iniciales.
  - `autoencoder`: el `ConvAutoencoder64` de `main` que entrenó la compañera (`checkpoints/best_modelautoencoder.pt`, latente de 64, 10 épocas, MSE de validación 0,00032). Capas: las cuatro convoluciones del encoder promediadas y el latente. Sustituye al autoencoder que iba a entrenarse aquí.
- **E3** a la misma profundidad con los 15 modelos (sin MLP): `resultados/transferencia_ronda2.csv`.
- **E3b** (stitching real) con 10 receptores (los 9 especialistas CNN y `r18_forma`) y los 15 donantes: `resultados/e3b_stitching_ronda2.csv`.
- **Resumen con intervalos:** `e3_semillas.py` → `e3_semillas_resumen.csv`, `e3b_semillas_resumen.csv` y `figuras/e3_semillas.png`. En "tareas distintas" se da la media de cada zoo y su desviación; en el resto, la desviación entre pares.

**Arreglo necesario:** el autoencoder tiene canales muertos (94 de 128 en c3) y la red sin entrenar 3 en c4. Al blanquear se dividía por cero. Ahora `k` se limita al rango numérico (componentes con desviación > 10⁻⁵ de la primera; `mapas.rango`). Los 8 modelos de ayer tienen rango completo, así que sus resultados no cambian.

## Resultados

### Las cifras de ayer se mantienen con tres semillas

Retención, tareas distintas (66 pares; media ± desviación entre los tres zoos):

| Capa | Procrustes | Blanqueada | Ridge |
|---|---|---|---|
| Sondas c3 | 0,23 ± 0,02 | **0,58 ± 0,00** | 0,57 ± 0,01 |
| Sondas c4 | 0,02 ± 0,00 | **0,55 ± 0,01** | 0,39 ± 0,01 |
| Stitching c3 | 0,06 ± 0,02 | **0,29 ± 0,02** | 0,17 ± 0,03 (afín) |
| Stitching c4 | 0,02 ± 0,01 | **0,26 ± 0,01** | 0,20 ± 0,03 (afín) |

- La variación entre semillas es de 0,00-0,03: **mucho menor que la diferencia entre mapas** (0,3-0,5). La variación grande está entre pares (sd 0,2-0,27), es decir, depende de qué tarea va a cuál, no de la semilla.
- Misma tarea con otra semilla: 0,99 con la blanqueada y 0,96 con Procrustes en c3 (18 pares, sd ≤ 0,02).
- Misma tarea con otra arquitectura (CNN ↔ ResNet): 0,97 frente a 0,68 en c3, con una dispersión mucho mayor en Procrustes (sd 0,26).

### Los controles: los mejores donantes no son los especialistas

Retención con la blanqueada como donante hacia los especialistas (sondas, c4 / stitching real, c4):

| Donante | Sondas c4 | Stitching c4 |
|---|---|---|
| Especialista de otra tarea | 0,50 | 0,24 |
| **Red sin entrenar** | **0,72** | **0,45** |
| **Autoencoder** | **0,85** | **0,54** |
| SimCLR (`r18_simclr`) | 0,74 | 0,49 |
| ResNet con etiquetas aleatorias | 0,43 | 0,26 |

Controles negativos (rotación aleatoria y anclas barajadas): |retención| ≤ 0,02 en todas las categorías.

- **Una red sin entrenar es mejor donante que un especialista entrenado en otra tarea.** Es lo que ya apuntaba el piloto. La explicación encaja con E2: la red sin entrenar conserva casi toda la información de la imagen (en c4 se lee el tono del objeto al 0,97 y la forma al 0,84), mientras que un especialista descarta lo que no es su tarea.
- **Consecuencia para la tesis:** la transferencia mide sobre todo **cuánta información conserva el donante** en una forma que un mapa lineal pueda reubicar, no cuánto "convergen" las dos redes. Una red aleatoria no ha aprendido nada en común con el especialista y aun así se cose mejor. Cualquier lectura platónica ("las redes convergen a la misma representación") tiene que controlar esto. Lo que sí sostiene la red sin entrenar es la parte funcional: blanquear permite reubicar información que Procrustes no reubica (0,72 frente a 0,19).
- El autoencoder es el mejor donante en c4/emb (0,85 con sondas): reconstruir obliga a conservar todos los factores. En c1-c3 es peor que los demás (0,27-0,34), probablemente por sus muchos canales muertos.

## Cautelas

- El autoencoder se entrenó con el 70% de las 480.000 imágenes, así que vio sin etiquetas el 70% de las anclas y de la evaluación. No hay fuga de etiquetas, pero no es una evaluación limpia en imágenes nuevas.
- Su arquitectura es distinta (convoluciones 4×4 sin BatchNorm, latente de 64 sin promediar), así que "autoencoder frente a especialista" mezcla objetivo y arquitectura.
- Sin MLP en esta ronda (solo se repitieron los mapas cerrados y ridge).
