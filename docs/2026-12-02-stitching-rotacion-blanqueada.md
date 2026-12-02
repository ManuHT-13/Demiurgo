# La rotación de Plato's Key no ve la información escondida; la rotación blanqueada sí

**Fecha:** 2026-12-02

Primer experimento de la línea "Plato's Key en visión": coser (stitching) una red en otra con un mapa en forma cerrada y medir si la receptora sigue acertando. Es una prueba piloto pequeña (dos especialistas, una semilla), hecha en CPU.

## Respuesta corta

- **La rotación con escala de Plato's Key infravalora mucho lo que comparten dos redes.** En `block3`, el especialista en el color del suelo contiene el color de la pared al 99,7 % (sonda lineal), pero cosido con Procrustes en el especialista en la pared solo deja un 33,5 % de acierto.
- **Una rotación entre los espacios blanqueados recupera casi todo:** 93,8 % en el mismo caso. Sigue siendo una rotación en forma cerrada (una SVD), solo que cada dirección pesa por su correlación con la otra red y no por su varianza.
- **Supera incluso al mapa afín por mínimos cuadrados** (59,0 %), que es el mejor mapa lineal en MSE. Minimizar el error no es lo mismo que dejar las activaciones donde la receptora las sabe leer.
- **Ninguna rotación recupera lo que el donante descartó.** En las capas finales, el especialista en suelo ya ha perdido el color de la pared (sonda: 14 %) y ningún mapa pasa del 39 %. Una red **sin entrenar** como donante transfiere mejor que un especialista entrenado en las capas finales (97,9 % frente a 38,9 %).

Encaja con el resultado de [¿Convergen las representaciones?](2026-12-01-respuesta-hipotesis-platonica.md): los modelos supervisados esconden los factores que no son su objetivo en direcciones de poca varianza. Ahí se veía con sondas y el jacobiano; aquí se ve **de forma funcional**: la información está y es utilizable por otra red, pero un mapa ponderado por varianza no la encuentra.

## Montaje

- **Datos:** 3D Shapes reducido a 32×32 px, 60.000 imágenes al azar (40k para entrenar, 10k para ajustar mapas, 10k de test). Mapas ajustados con 2.000 imágenes y evaluados en otras 2.000.
- **Modelos:** `SmallCNN` (4 bloques convolucionales 32→64→128→128 canales y un embedding de 128). Especialistas en `floor_hue` y `wall_hue` (100 % en test, 3 épocas) y la misma red sin entrenar como control.
- **Stitching:** las activaciones del donante tras la etapa ℓ se mapean a las de la receptora y la receptora sigue desde ahí. En capas convolucionales cada posición de cada imagen es una muestra, así que el mapa es una convolución 1×1.
- **Mapas** ([stitching.py](../src/demiurgo/analysis/stitching.py)):
  - `procrustes`: `μ_B + s·R·(z − μ_A)`, como en Plato's Key.
  - `whitened`: `μ_B + C_B^½ · R · C_A^(−½) · (z − μ_A)`, con R el Procrustes entre los espacios blanqueados.
  - `affine`: mínimos cuadrados con un ridge pequeño.
  - Controles: rotación aleatoria con la misma escala y Procrustes ajustado con imágenes desemparejadas.
- **Sonda:** regresión logística sobre las activaciones promediadas espacialmente. Indica qué contiene el donante.

Código: [stitch_small_cnn.py](../scripts/stitch_small_cnn.py). Datos: `results/stitching_small_cnn/`.

## Resultados

![Stitching por profundidad](../results/stitching_small_cnn/stitching_por_profundidad.png)

Acierto de la receptora tras coser (azar = 0,10):

| Donante → receptora (factor leído) | Etapa | Sonda | Procrustes | Blanqueada | Afín | Aleatoria | Desemparejada |
|---|---|---|---|---|---|---|---|
| suelo → pared (`wall_hue`) | block2 | 0,99 | 0,79 | **0,95** | 0,85 | 0,08 | 0,10 |
| | block3 | 1,00 | 0,34 | **0,94** | 0,59 | 0,12 | 0,10 |
| | block4 | 0,44 | 0,11 | **0,39** | 0,27 | 0,11 | 0,09 |
| pared → suelo (`floor_hue`) | block3 | 0,99 | 0,70 | **0,96** | 0,95 | 0,10 | 0,08 |
| | block4 | 0,58 | 0,10 | **0,43** | 0,43 | 0,11 | 0,09 |
| sin entrenar → pared | embedding | 0,99 | 0,81 | **0,98** | 0,98 | 0,10 | 0,05 |
| sin entrenar → suelo | block4 | 0,97 | 0,43 | **0,75** | 0,67 | 0,11 | 0,14 |

Coser una red consigo misma da 1,00 con cualquier mapa ajustado, así que los fallos no vienen de la implementación.

### Lectura

1. **Las curvas de Procrustes caen antes que la sonda.** La información está, pero la rotación no llega a ella. La diferencia es máxima en `block3`, justo antes de que el especialista descarte el otro factor.
2. **La rotación blanqueada sigue a la sonda** hasta que la sonda cae. A partir de ahí el límite es la información (Ananke) y no el mapa.
3. **Blanqueada ≥ afín** en casi todos los casos, a pesar de que la afín tiene más parámetros. Una explicación plausible, sin comprobar: la regresión encoge la varianza de la salida hacia la media, y las ReLU y BatchNorm siguientes de la receptora dependen de la escala. La blanqueada, por construcción, reproduce la covarianza de B.
4. **La red sin entrenar es el mejor donante en profundidad.** Con pesos aleatorios conserva casi todos los factores hasta el embedding (sondas de 0,93-0,99), mientras que el especialista se deshace de lo que no necesita.

## Cautelas

- **Muy pequeño:** dos especialistas, ambos de color, una semilla y una sola arquitectura. Falta comprobarlo con la forma, la orientación, el generalista multitarea y una segunda semilla (los modelos están configurados en el script; tardan unos 11 min cada uno en CPU).
- **La sonda no es una cota superior estricta:** en el embedding, pared → suelo da 0,42 con la blanqueada y 0,30 con la sonda. En esa etapa lo que sigue es lineal, así que la sonda (logística con C = 1 y 300 iteraciones) está algo infraajustada.
- **El control desemparejado no es azar en `block1` y `block2`:** se mantiene la correspondencia de posiciones espaciales, y la media por posición ya contiene algo de estructura (en una red cosida consigo misma llega a 0,92 en `block2`). Entre redes distintas se queda en 0,08-0,33.
- Plato's Key, en LLMs, dice que la rotación blanqueada **rara vez mejora** a la rotación simple. Aquí mejora mucho. Si se confirma, es una diferencia interesante entre los dos dominios, o entre modelos grandes y especialistas pequeños.

## Registro de lo realizado

1. **Entorno.** En este portátil no estaban el dataset ni los checkpoints de las ResNet-18 (`*.pt` está en `.gitignore`). Se descargó 3D Shapes con `scripts/download_3dshapes.py` y se creó la caché `data/raw/3dshapes_32px_n60000_seed0.npz`. Se usa el Python de miniforge (`C:\ProgramData\miniforge3\python.exe`), porque el entorno `demiurgo` de esta máquina no tiene h5py, scipy ni sklearn.
2. **Código nuevo:**
   - [small_cnn.py](../src/demiurgo/models/small_cnn.py): CNN que se puede cortar y reanudar en cualquier etapa.
   - [stitching.py](../src/demiurgo/analysis/stitching.py): los mapas en forma cerrada. Comprobado que recuperan una rotación conocida y que el blanqueado reproduce la covarianza de B.
   - [stitch_small_cnn.py](../scripts/stitch_small_cnn.py): fases `prepare`, `train` (`--only`, `--threads`) y `stitch`.
   - [report_stitch_small_cnn.py](../scripts/report_stitch_small_cnn.py): tablas y figuras pensadas para el zoo completo, con el generalista como receptor. Todavía sin usar.
   - [unpaired.py](../src/demiurgo/analysis/unpaired.py): blanqueado por separado, Sinkhorn, Wasserstein Procrustes con recocido de la entropía y Gromov-Wasserstein. Implementados a mano porque POT no está instalado. **Sin probar todavía.**
   - [unpaired_small_cnn.py](../scripts/unpaired_small_cnn.py): fases `sweep` (barrido de muestras, eps y ridge, y afín reescalado a la covarianza de B) y `wasserstein` (sin parejas, frente al oráculo emparejado). **Sin ejecutar hasta el final.**
3. **Entrenados:** `spec_floor_hue_s0` y `spec_wall_hue_s0` (3 épocas, 100 % en test). El zoo completo se cortó para tener resultados antes; el de color del objeto quedó a medias y se descartó.
4. **Stitching ejecutado** con esos dos y `untrained_s0`: 2.000 imágenes para ajustar y 2.000 de test, unos 15 min en CPU. Resultados en `results/stitching_small_cnn/`.
5. **Interrumpido al cerrar el portátil:** el entrenamiento de la semilla 1 (`spec_floor_hue_s1` iba por la época 1 de 3) y la primera prueba de Wasserstein Procrustes (`block3`, vista `pooled`), que no llegó a escribir resultados.

## Siguientes pasos

1. **Segunda semilla** y repetir el stitching: `python scripts/stitch_small_cnn.py --threads 4 train --only spec_floor_hue_s1 spec_wall_hue_s1`, y después `stitch`.
2. **Barrido de muestras con ridge:** `python scripts/unpaired_small_cnn.py --seeds 0 1 sweep`. Dice cuántas parejas necesita cada mapa y si el afín pierde por encoger la varianza (`affine_cov`).
3. **Wasserstein Procrustes sobre las redes blanqueadas, sin parejas:** `python scripts/unpaired_small_cnn.py --seeds 0 1 wasserstein`. Se compara con el 93,8 % emparejado. Si el coste de transporte del oráculo es menor que el de la solución encontrada, el fallo es de optimización; si no, de identificabilidad. Conviene probar primero con `--stages block3 --views pooled --restarts 1` para medir el tiempo.
4. Entrenar el resto del zoo y repetir con un generalista como receptor, que lee los 6 factores a la vez (`report_stitch_small_cnn.py`).
5. Repetir con las ResNet-18 de la otra máquina (supervisado en forma y SimCLR), donde ya se sabe que una rotación explica el 4 % y un afín el 37 %.
6. Demiurgo v0: hub con GCCA, la versión multimodelo de la rotación blanqueada.
