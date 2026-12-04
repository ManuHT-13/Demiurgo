# Demiurgo en 3D Shapes: la rotación blanqueada, no la de Plato's Key, es el mapa cerrado que funciona en visión

**Fecha:** 2026-12-02

Ejecución completa de la secuencia E0-E5 de [secuencia_experimentos.md](../secuencia_experimentos.md) en GPU, con 8 modelos de dos arquitecturas, más el stitching real dentro de la red que ya hacía el piloto ([2026-12-02-stitching-rotacion-blanqueada.md](2026-12-02-stitching-rotacion-blanqueada.md)). Código, configuración y notas por fase en [hub/](../hub/).

## Respuesta corta

- **La rotación con escala de Plato's Key infravalora mucho lo que comparten dos redes de visión.** Entre especialistas de tareas distintas, en la cuarta capa, Procrustes transfiere el 2% (sonda) o el 1% (stitching real), y la **rotación blanqueada** el 52% o el 24%. Sigue siendo un mapa cerrado de una SVD. Pasa en 56 pares de modelos, entre CNN y ResNet, y los controles dan 0.
- **La razón es que la información está, pero en direcciones de poca varianza.** Un especialista en forma permite leer el color del suelo al 98% en su capa media, pero el CKA con el target ideal es 0,05. Procrustes pondera por varianza y no lo ve; la blanqueada pondera por correlación.
- **La similitud geométrica no sirve para elegir dónde coser**, como en Plato's Key con LLMs. CKA y las demás puntuaciones sin etiquetas eligen la primera capa; la transferencia buena está en las capas 3-4.
- **El hub blanqueado sirve para enchufar modelos nuevos:** con una sola SVD, una cabeza entrenada antes recupera el 85-95% de lo que daría reentrenar. Pero solo supera en 2-6 puntos a los mapas directos por pares también blanqueados: casi toda la mejora viene del blanqueado, no del hub (ver "Revisión de sesgos").
- **La edición por subespacios nombrados funciona cuando el espacio está blanqueado** (cambiar el color del suelo, la pared o el objeto: 90-100% de acierto), pero la ventaja viene del blanqueado, no de la fusión en el hub.
- **Lo que no salió:** detectar las capas buenas sin etiquetas, y que el hub gane a la concatenación en compacidad o edición.

## Montaje

- **Hardware:** GTX 1660 SUPER (6 GB), Ryzen 5 3600, 17 GB de RAM. Una época de 100.000 imágenes de 64×64 tarda 48 s.
- **Datos:** 3D Shapes a 64×64, subconjunto aleatorio de 120.000 imágenes: 100.000 de entrenamiento, 8.956 anclas para ajustar mapas y 9.017 de evaluación, sin solapar. Se excluyeron de anclas y evaluación las ~2.000 imágenes con las que se entrenaron las ResNet18.
- **Modelos (8):**
  - Entrenados aquí (CNN de 4 bloques + embedding de 128, 3 épocas, 100% en su factor): `forma_s0`, `forma_s1`, `color_s0`, `color_s1` y `escala_orient`.
  - ResNet18 ya entrenadas en `main`: `r18_forma`, `r18_simclr` y `r18_aleatorio` (etiquetas aleatorias, 25% en test).
  - No se llegaron a entrenar el autoencoder, la CNN con etiquetas aleatorias ni la red sin entrenar: se paró E1 para terminar con lo que había.
- **Capas:** 5 por modelo (c1-c4 y la final), con el promedio espacial guardado en `float16`. En las ResNet: stem, layer1, layer2, layer3 y layer4.
- **Juez de reconstrucciones:** las cabezas de los especialistas para forma, tono del objeto, escala y orientación, y el prototipo de color de una zona fija para el suelo y la pared. Sobre imágenes reales acierta el 99,4-100%.

## Resultados

### E2. Qué contiene cada capa

![Contenido por capa](../hub/salidas/figuras/e2_contenido_por_capa.png)

- **Capas medias generales, finales específicas.** En `forma_s0`, la capa media se puede leer suelo 0,98, pared 0,99, orientación 0,94 y escala 0,81. En la final todo cae al azar salvo la forma (1,00).
- **Sonda alta con CKA bajo** en casi todos los factores que no son la tarea del modelo: la información está en direcciones de poca varianza.
- **La ResNet descarta menos que la CNN** con la misma tarea (en su capa final, la pared se lee al 0,90 y la orientación al 0,70), y **SimCLR pierde la orientación al final** (0,87 → 0,23), probablemente por invarianza a sus aumentaciones (sin comprobar en su config).

### E3. Transferencia con mapas cerrados (sonda del receptor)

![Transferencia por profundidad](../hub/salidas/figuras/e3_transferencia_por_profundidad.png)

Retención (0 = azar, 1 = techo del receptor), a la misma profundidad:

| Categoría | Capa | Procrustes | Blanqueada | Ridge | MLP |
|---|---|---|---|---|---|
| Tareas distintas (22 pares) | c3 | 0,22 | 0,56 | 0,56 | 0,81 |
| | c4 | 0,02 | 0,52 | 0,36 | 0,74 |
| Misma tarea, otra arquitectura | c3 | 0,69 | 0,97 | 0,97 | 1,00 |
| Misma tarea, otra semilla | c3 | 0,94 | 0,99 | 0,99 | 1,00 |

Controles (rotación aleatoria, anclas barajadas): 0,00-0,004 de media.

Caso análogo al del piloto: `escala_orient` → `forma_s0` leyendo la forma en c3 da sonda del donante 0,98, Procrustes 0,67 y blanqueada **0,93** (en el piloto: 1,00, 0,34 y 0,94).

Las mismas traducciones, decodificadas con el decoder de `r18_simclr`:

![Decoder traducido](../hub/salidas/figuras/e3_decoder_traducido.png)

Con la blanqueada, la imagen se reconstruye casi igual que con el embedding propio (SSIM 0,57-0,72 frente al techo de 0,79). Con Procrustes se rompe (0,31-0,52) y con la rotación aleatoria se pierde (0,17).

### E3b. Stitching real dentro de la red

![Stitching real](../hub/salidas/figuras/e3b_stitching_por_profundidad.png)

Las activaciones espaciales del donante se mapean posición a posición y la receptora termina su propio pase hasta su cabeza.

| Categoría | Capa | Procrustes | Blanqueada | Afín | Controles |
|---|---|---|---|---|---|
| Misma tarea | c3 | 0,59 | 0,80 | 0,68 | ≤ 0,01 |
| | c4 | 0,77 | 0,99 | 1,00 | ≤ 0,01 |
| Tareas distintas | c3 | 0,05 | 0,27 | 0,14 | ≤ 0,01 |
| | c4 | 0,01 | 0,24 | 0,17 | ≤ 0,01 |
| SimCLR → especialista | c3 | 0,23 | 0,48 | 0,30 | ≤ 0,01 |

El orden se mantiene dentro de la red. Las cifras son más bajas que con sondas, porque la receptora tiene que usar la información con su propia red especializada.

### E4. Cadenas y detección de capas

- **Cadenas:** A→B→C conserva el 80-90% de A→C (Plato's Key: 99%). La diferencia se explica porque el intermediario a menudo descarta lo que C necesita.
- **Detección sin etiquetas:** la mejor puntuación (CKA o similitud de Procrustes) correlaciona ρ = 0,63 con la transferencia de Procrustes, pero solo ρ = 0,24 con la de la blanqueada. Eligiendo capas con ella se obtiene 0,39 frente a 0,71 del oráculo. Las puntuaciones eligen c1→c1 en casi todos los pares; el oráculo con la blanqueada, c3-c4. **Similitud geométrica no es intercambiabilidad funcional.**

### E5. Hub

Hub con `r18_forma`, `color_s0`, `escala_orient` y `r18_simclr` en la capa media.

| Prueba | Resultado | ¿Gana a la concatenación? |
|---|---|---|
| Compacidad | 79 dimensiones dan 0,992 en los 6 factores (concatenación: 512 dimensiones, 0,999) | No: un PCA de la concatenación a 64 dimensiones da 0,991 |
| Plug-in (modelo nuevo con 1 SVD) | Hub blanqueado: 0,63-0,83 (reentrenar: 0,70-0,93; mejor mapa por pares blanqueado: 0,61-0,78) | Sí, por 2-6 puntos |
| Forja (cambiar un factor) | Blanqueada: cambio correcto 0,57-0,68, resto conservado 0,92-0,95; colores 0,90-1,00, forma y orientación 0,52, escala 0,16 | No: la concatenación blanqueada edita igual o mejor |
| Redundancia | El hub explica el 87-93% de cualquier modelo nuevo, también el de etiquetas aleatorias | No discrimina |

![Forja](../hub/salidas/figuras/e5_c3_blanqueado_forja.png)

En la capa final no hay nada compartido y el hub pierde información, como era de esperar.

## Cautelas

- **Una sola tanda:** una semilla por modelo (dos en forma y color) y un solo subconjunto de datos. Faltan intervalos.
- **Controles que faltan:** el autoencoder y la red sin entrenar (en el piloto, la red sin entrenar era el mejor donante en profundidad).
- **La MLP supera a veces la sonda lineal del donante** (0,92 frente a 0,66): parte de la información está codificada de forma no lineal, así que la sonda lineal no es una cota superior.
- **La retención relativa al techo engaña al elegir capas** (premia receptores con techo bajo). Para elegir capas hay que usar el acierto absoluto.
- **Novedad sin contrastar:** que blanquear (o CCA) alinee mejor que Procrustes puede estar descrito en la literatura de SVCCA y CCA para comparar representaciones. Lo propio aquí sería el banco controlado con verdad terreno y la lectura funcional (stitching, decoder y forja). Hay que revisarlo antes de afirmarlo.
- **El juez de suelo y pared** usa una zona fija de la imagen; en reconstrucciones borrosas puede fallar por motivos distintos al factor.

## Revisión de sesgos (2026-12-03)

Revisión a posteriori de las decisiones que podían inclinar los resultados hacia la conclusión.

**Encontrado y corregido:**
- **Plug-in de E5:** la línea base de mapas por pares usaba Procrustes sin blanquear, mientras que el hub estaba blanqueado. Con pares blanqueados, la ventaja del hub baja de ~15 a 2-6 puntos. Casi toda la mejora venía del blanqueado. Corregido arriba y en [E5](../hub/notas/E5_hub.md).

**Señalado, sin cambiar números:**
- **Ejemplo elegido a dedo:** el "caso análogo al piloto" (`escala_orient` → `forma_s0`, 0,67 → 0,93) es el par que más se le parece. Otros pares análogos dan una blanqueada más baja que la sonda del donante (0,66 frente a 0,84 en forma → color). La tabla completa está en [E3](../hub/notas/E3_alineacion.md).
- **Blanqueada frente a ridge:** gana en c1, c2 y c4, pero empata o pierde ligeramente en c3 en algunas categorías. "Igual o mejor" es más exacto que "gana".
- **El juez usa las cabezas de `forma_s0`, `color_s0` y `escala_orient`**, que también están en el zoo. Afecta por igual a todos los mapas que se comparan, así que no cambia el orden, pero las cifras absolutas de forja y decoder dependen de ese juez.
- **La sonda del receptor normaliza con las estadísticas de B**, lo que penaliza a cualquier mapa que no reproduzca la escala por dirección de B (Procrustes no lo hace; la blanqueada sí por construcción). Es parte del fenómeno, no un artefacto: el stitching real, con el código del piloto y sin sondas, da el mismo orden.

**Comprobado y sin problemas:**
- Sin solapes entre entrenamiento, anclas y evaluación; ninguna ancla ni imagen de evaluación vista por las ResNet.
- Etiquetas alineadas con los embeddings; los embeddings guardados se reproducen al recalcularlos (diferencia máxima 0,0005, redondeo de float16).
- Todos los mapas comparten el mismo PCA, las mismas anclas y la misma evaluación.
- Los modelos del hub y los candidatos se fijaron en el config antes de ver los resultados de E5.

## Registro de lo realizado

1. **Limpieza:** borrada solo `results/stitching_small_cnn/` (salida del piloto, recuperable con git). Se conservaron el código y las notas del piloto, y todo el trabajo de `main`.
2. **E0:** medido el hardware, creado el subconjunto y una época de prueba ([hub/notas/E0_preparacion.md](../hub/notas/E0_preparacion.md)).
3. **E1:** 5 CNN entrenadas (2,7 min cada una), 3 ResNet18 reutilizadas, 10 decoders (1,2 min cada uno) y juez compuesto ([E1](../hub/notas/E1_modelos.md)).
4. **E2:** sondas y CKA con nulo por permutaciones, 16 min ([E2](../hub/notas/E2_contenido_por_capa.md)).
5. **E3:** 56 pares × 25 pares de capas × 6 mapas, 26 min ([E3](../hub/notas/E3_alineacion.md)).
6. **E3b:** stitching real, 3 min ([E3b](../hub/notas/E3b_stitching_real.md)).
7. **E4:** cadenas y detección de capas, 6 min ([E4](../hub/notas/E4_cadenas_y_capas.md)).
8. **E5:** hub en tres variantes, 4-6 min cada una ([E5](../hub/notas/E5_hub.md)).
9. **Errores encontrados y corregidos por el camino:**
   - fuga de imágenes de entrenamiento de las ResNet en anclas y evaluación;
   - splits sin barajar (el subconjunto estaba ordenado por tono del suelo);
   - decoders con NaN en fp16;
   - lectura del h5 imagen a imagen que se atascaba;
   - figura de la forja desalineada.

   Todos se corrigieron antes de dar resultados.
10. No se hizo ningún commit.

## Siguientes pasos

> **2026-12-03:** hechos los pasos 1-4 y 6; ver [2026-12-03-demiurgo-hub-ronda2.md](2026-12-03-demiurgo-hub-ronda2.md).

1. **Semillas:** repetir E3 y E3b con 2-3 semillas por especialista (unos 3 min cada modelo) y dar intervalos.
2. **Controles que faltan:** autoencoder y red sin entrenar (`python e1_modelos.py --modelos autoencoder sin_entrenar`, descomentándolos en `hub/config.yaml`).
3. **Detección de capas con una puntuación blanqueada** (retrieval o correlación canónica media en el espacio blanqueado) para ver si se acerca al oráculo de la blanqueada.
4. **Revisión bibliográfica** de SVCCA, CCA y "Latent Space Translation" para delimitar qué es nuevo.
5. **Hablar con la tutora** con este documento: el núcleo (E2-E4 y el stitching) ya sostiene la pregunta del TFG.
6. **E6-E7** (recorridos del manifold y variante no emparejada) quedan pendientes; la no emparejada debería intentarse sobre los espacios blanqueados.
