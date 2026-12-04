# Qué comparten las redes: el mapa importa, el control sin entrenar decide y la métrica del manifold lo detecta sin etiquetas

**Borrador, 3 de diciembre de 2026.** Código y resultados en `hub/`; detalle de cada experimento en `docs/2026-12-03-demiurgo-hub-ronda2.md`.

## Resumen

La hipótesis de la representación platónica sostiene que redes entrenadas con objetivos distintos convergen hacia una representación común. Una forma habitual de comprobarlo es traducir la representación de una red a la de otra con una rotación de Procrustes. Lo estudiamos en 3D Shapes, donde se conocen los seis factores que generan cada imagen, y en CelebA.

Tres resultados:

1. **El mapa decide qué se ve.** Procrustes casi no transfiere nada entre especialistas de tareas distintas. Una rotación en el espacio blanqueado, en cambio, transfiere más de la mitad, porque la información útil está en direcciones de poca varianza.
2. **Una red sin entrenar es mejor donante que un especialista en 3D Shapes.** Así que la transferencia blanqueada mide cuánta información conserva el donante, no cuánto convergen las redes. En CelebA, en cambio, las redes entrenadas sí se separan del control, y un autoencoder sin etiquetas tiene dos tercios de esa separación.
3. **Proponemos comparar redes por la métrica que inducen sobre el manifold de los datos.** Sin etiquetas y sin ajustar mapas, predice la transferencia de Procrustes en las capas bajas y medias casi tanto como el contenido del donante, y detecta a los malos donantes que CKA no ve.

## 1. Introducción

Si dos redes convergen, debería existir un mapa sencillo entre sus representaciones. El estudio de "Plato's Key" usa Procrustes con escala global: una rotación que conserva distancias y que, por tanto, da más peso a las direcciones de mucha varianza.

Las medidas de similitud habituales tienen el mismo sesgo:
- CKA apenas ve cambios fuera de las primeras componentes principales (Ding et al., 2021);
- la similitud no predice el rendimiento del stitching (Csiszárik et al., 2021).

Planteamos tres preguntas con verdad terreno y con controles negativos:
1. ¿Qué mapa reubica la información de una red en otra?
2. ¿Qué parte de esa transferencia indica algo aprendido en común?
3. ¿Hay una forma de comparar redes, ligada a la geometría del manifold de los datos, que prediga cuánto se puede coser entre ellas?

## 2. Métodos

**Datos y modelos.**
- **3D Shapes** (Burgess y Kim, 2018), 64×64, con seis factores conocidos.
  - CNN de 4 bloques entrenadas como especialistas en un factor (forma, tono del objeto, o escala y orientación), con tres semillas por tarea.
  - ResNet18 supervisada, SimCLR y con etiquetas aleatorias.
  - Un autoencoder y la misma CNN sin entrenar.
- **CelebA** (Liu et al., 2015), 64×64.
  - La misma CNN como especialista en grupos de atributos (pelo, boca, género y edad, accesorios), con dos semillas.
  - Tres redes sin entrenar y tres autoencoders de la misma arquitectura.

**Mapas.** Se ajustan sobre anclas emparejadas en el espacio PCA de cada capa:
- Procrustes con escala global;
- **rotación blanqueada:** Procrustes tras dividir cada componente por su desviación; equivale a CCA y es el caso α = 0 de Williams et al. (2021);
- versiones intermedias σ^β;
- ridge;
- rotación aleatoria como control.

**Transferencia.** La representación del donante se mapea al receptor y se mide de dos formas:
- con la sonda lineal del receptor;
- con stitching real: el mapa se inserta dentro de la red receptora y se usa su propia salida (Lenc y Vedaldi, 2015; Bansal et al., 2021).

**Retención** = (acierto − azar) / (techo − azar), donde el techo es el propio receptor. En CelebA se usa el acierto balanceado.

**Contenido del donante:** lo que su propia sonda lee de los atributos del receptor.

**Geometría del manifold.**
- **Mundo flexible (E8b).** En 3D Shapes, la distancia entre dos imágenes en cada red se compara con lo que predice cualquier función de sus diferencias de factores: la media de los demás pares con la misma combinación de diferencias, dejando fuera el propio par. Lo que queda depende de *dónde* se está en el manifold: son deformaciones locales.
- **Métrica inducida (E9).** En cada uno de 400 puntos se toman vecinos y se mide en qué vector se convierte, dentro de la red, el paso de la imagen base a cada vecino (J). G = JᵀJ es la métrica que la red induce sobre el manifold en ese punto. Dos redes se comparan por el coseno medio entre sus G normalizadas.
  - G no cambia si se rota la red, así que no hace falta ajustar ningún mapa.
  - Los vecinos son pasos de factor en 3D Shapes, y en CelebA las 8 caras más cercanas en píxeles, sin etiquetas.

## 3. Resultados

**3.1 El mapa importa más que las redes.** Retención entre especialistas de tareas distintas en 3D Shapes, media ± desviación entre tres zoos de semillas independientes:

| c4 | Procrustes | Rotación blanqueada |
|---|---|---|
| Sondas | 0,02 ± 0,00 | **0,55 ± 0,01** |
| Stitching real | 0,02 ± 0,01 | **0,26 ± 0,01** |

Al blanquear por pasos (β = 0 → 1), la retención sube de forma casi monótona: 0,02 → 0,05 → 0,18 → 0,46 → 0,52. Con la misma tarea y otra arquitectura, Procrustes da 0,68 y la blanqueada 0,97.

**3.2 El control sin entrenar cambia la lectura.** En 3D Shapes, una CNN sin entrenar es mejor donante que un especialista de otra tarea: 0,72 frente a 0,50 con sondas y 0,45 frente a 0,24 en el stitching (c4). Un especialista descarta lo que no es su tarea; una red sin entrenar lo conserva todo. La transferencia blanqueada mide, por tanto, contenido y no convergencia.

**3.3 En CelebA hay algo compartido, y viene sobre todo de los datos.** Retención hacia un especialista, con intervalos bootstrap sobre pares:

| Donante | Procrustes, c3 | Procrustes, c4 | Stitching blanqueado, c4 |
|---|---|---|---|
| Especialista de otra tarea | **0,45** [0,41, 0,48] | **0,28** [0,24, 0,32] | 0,45 [0,41, 0,50] |
| Autoencoder (misma CNN, sin etiquetas) | 0,34 [0,30, 0,38] | 0,22 [0,20, 0,24] | **0,53** [0,48, 0,58] |
| Red sin entrenar | 0,15 [0,11, 0,19] | 0,09 [0,08, 0,11] | 0,34 [0,28, 0,40] |

- **Las redes entrenadas ganan al control** en 118 de 120 comparaciones con Procrustes.
- **El autoencoder tiene dos tercios de esa separación** y es el mejor donante en el stitching blanqueado.
- **En la capa media**, Procrustes transfiere más de lo que explican las correlaciones entre atributos: +0,17 [0,14, 0,21] sobre lo que se predice solo con las etiquetas de la tarea del donante. En c4 no se detecta exceso: +0,03 [−0,01, 0,06].

**3.4 Las redes comparten deformaciones locales del manifold, pero solo en las capas bajas.** En 3D Shapes, el mundo flexible explica el 92% de la geometría de los píxeles, pero solo el 10-40% de la de las redes en c1-c3.

Lo que queda, la parte que depende de la posición en el manifold, se comparte mucho entre todas las redes en c1:
- especialistas de tareas distintas: 0,83;
- especialista y red sin entrenar: 0,75.

Esa parte compartida solo se parece en parte a la de los píxeles (0,15-0,31). En c4 y emb, entre tareas distintas, desaparece (≈ 0,02), y solo persiste con la misma tarea (0,31-0,43).

Lo compartido en las capas bajas viene de la arquitectura, no del aprendizaje.

**3.5 La métrica inducida predice la transferencia sin etiquetas.** En 3D Shapes, con vecinos por factor, la métrica predice la transferencia blanqueada mejor que CKA (Spearman 0,44 frente a 0,33). Pero el contenido del donante predice mucho mejor (0,80), y descontado el contenido no queda nada sumando las capas.

En CelebA, sin etiquetas y frente a la transferencia de Procrustes (96 pares por capa, Spearman):

| | c1 | c2 | c3 | c4 | emb |
|---|---|---|---|---|---|
| Contenido del donante (usa etiquetas) | **0,81** | **0,83** | 0,79 | 0,19 | 0,65 |
| Métrica con caras vecinas | 0,70 | 0,68 | **0,83** | 0,16 | 0,31 |
| CKA | 0,06 | 0,10 | 0,12 | **0,73** | **0,79** |

- **Hasta c3, la métrica iguala casi al contenido** y aporta información propia (parcial descontando el contenido: 0,43-0,72).
- **Es robusta al vecindario:** ±0,02 con 4, 8 o 16 vecinos.
- **Su ventaja es reconocer a los malos donantes.** En c3, la métrica separa a la red sin entrenar de los especialistas (0,48 frente a 0,80), mientras que CKA la puntúa como más parecida a ellos (0,41 frente a 0,35).
- **Entre redes del mismo tipo, y en las capas profundas, CKA es mejor.**
- **Son complementarias:** la media de sus rangos es la mejor puntuación sin etiquetas sumando todas las capas (0,83).

## 4. Discusión

**Sobre la hipótesis platónica.** La versión fuerte, en la que especialistas de tareas distintas convergen, no se sostiene en 3D Shapes. Allí la transferencia sigue al contenido del donante, y lo que las redes comparten más allá del mundo está en las capas bajas, igual en una red sin entrenar.

Con datos reales aparece una convergencia moderada, impulsada sobre todo por los datos y no por la tarea. Un autoencoder sin etiquetas tiene la mayor parte de ella, y los autoencoders de distinta semilla inducen casi la misma métrica entre sí (0,99). Esa convergencia solo la ven los mapas y las medidas que ponderan la varianza (Procrustes, CKA, la métrica cruda).

**Lecciones de método.**
1. El mapa elegido puede ocultar información que existe.
2. Toda afirmación de convergencia necesita al lado una red sin entrenar.
3. Mirar la geometría local del manifold, y no solo la global, permite comparar redes sin ajustar mapas y sin etiquetas.

**Limitaciones.**
- Imágenes de 64×64 y redes pequeñas.
- En CelebA, un tercio del entrenamiento y 5 épocas.
- Los intervalos son bootstrap sobre pares que comparten modelos, así que son algo optimistas.
- No se ha separado si el autoencoder converge por "representar caras" o por "reconstruir píxeles" (falta un objetivo contrastivo).
- La métrica inducida se ha validado en un solo conjunto sin etiquetas.

## Referencias

- Bansal, Nakkiran y Barak (2021). *Revisiting model stitching to compare neural representations.* NeurIPS.
- Burgess y Kim (2018). *3D Shapes dataset.* DeepMind.
- Csiszárik et al. (2021). *Similarity and matching of neural network representations.* NeurIPS.
- Ding, Denain y Steinhardt (2021). *Grounding representation similarity through statistical testing.* NeurIPS.
- Huh, Cheung, Wang e Isola (2024). *The Platonic representation hypothesis.* ICML.
- Kornblith, Norouzi, Lee y Hinton (2019). *Similarity of neural network representations revisited.* ICML.
- Lenc y Vedaldi (2015). *Understanding image representations by measuring their equivariance and equivalence.* CVPR.
- Liu, Luo, Wang y Tang (2015). *Deep learning face attributes in the wild.* ICCV.
- Williams, Kunz, Kornblith y Linderman (2021). *Generalized shape metrics on neural representations.* NeurIPS.
