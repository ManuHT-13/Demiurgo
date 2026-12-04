# Demiurgo, ronda 2: las cifras aguantan con semillas; en 3D Shapes una red sin entrenar se cose mejor que un especialista, en CelebA no en todas las medidas

**Fecha:** 2026-12-03 · Continúa [2026-12-02-demiurgo-hub-resultados.md](2026-12-02-demiurgo-hub-resultados.md) con los siguientes pasos 1-4 y 6 (el 5, hablar con la tutora, queda para ella) y añade un piloto en CelebA. Código en [hub/](../hub/), con notas por fase en [hub/notas/](../hub/notas/).

**Métrica.** Todas las cifras de transferencia son **retención** = (acierto − azar) / (techo − azar):

- el **techo** es el acierto del propio receptor sin coser: con sondas, el de su sonda sobre sus activaciones; en el stitching real, el de su propia salida;
- 0 equivale al azar y 1 a lo que lee el propio receptor;
- en 3D Shapes el acierto es el normal, con azar 1/número de valores del factor;
- en CelebA es el **acierto balanceado** (media de sensibilidad y especificidad), con azar 0,5, porque los atributos están desequilibrados.

Por eso las cifras de los dos conjuntos son comparables en su orden, pero no punto a punto.

## Respuesta corta

- **Las cifras de ayer se mantienen con tres semillas.** Entre tareas distintas en c4, la rotación blanqueada retiene 0,55 ± 0,01 (desviación entre tres zoos independientes) y Procrustes 0,02 ± 0,00. En el stitching real, 0,26 ± 0,01 frente a 0,02 ± 0,01. Lo que varía es el par de tareas, no la semilla.
- **El efecto es graduado.** Al pasar de Procrustes (sin blanquear) a la blanqueada por pasos intermedios, la transferencia sube de forma casi monótona (0,02 → 0,05 → 0,18 → 0,46 → 0,52 en c4). Es la prueba más directa de que lo que importa es cómo se pondera la varianza.
- **En 3D Shapes, una red sin entrenar es mejor donante que un especialista de otra tarea; en CelebA no se repite en todas las medidas.**
  - En 3D Shapes (c4, blanqueada): 0,72 frente a 0,50 con sondas y 0,45 frente a 0,24 en el stitching real. El autoencoder de la compañera lo es todavía más (0,85 y 0,54). Ahí la transferencia blanqueada mide sobre todo cuánta información conserva el donante.
  - En CelebA, la blanqueada con sondas empata (0,57 y 0,57 en c4). En cambio, Procrustes y el stitching real favorecen a los entrenados (sección 8).
  - Cualquier lectura "platónica" necesita el control de la red sin entrenar al lado.
- **El mapa no es nuevo:** la rotación blanqueada es el caso α = 0 de las métricas de forma de Williams et al. (2021), equivalente a CCA. Lo propio es la comparación funcional con verdad terreno y la explicación (información en direcciones de poca varianza).
- **Detectar sin etiquetas dónde coser mejora pero no se resuelve:** el retrieval en el espacio blanqueado elige capas con un acierto de 0,52 (CKA, 0,39; al azar, 0,45; oráculo, 0,71).
- **E6 (recorridos):** en la capa media, los recorridos de un factor sobreviven a la blanqueada (factor leído en el 71% de los pasos y resto conservado en el 74%, frente al 49% y 53% de Procrustes), pero con ruido: el recorrido mapeado es más largo y quebrado. Ridge da recorridos más suaves con la misma lectura.
- **E7 (sin pares): negativo.** Gromov-Wasserstein recupera la rotación cuando es el mismo modelo con imágenes distintas, pero no entre modelos distintos. Los grupos de 3D Shapes son simétricos y la geometría sola no sabe cuál es cuál. Blanquear empeora el problema sin pares.
- **CelebA (piloto con red sin entrenar): aquí los entrenados se separan del control con Procrustes y en el stitching real.**
  - **Procrustes:** los especialistas de otra tarea transfieren 0,45 en c3 y 0,28 en c4, frente a 0,15 y 0,09 desde una red sin entrenar (3 semillas; ganan en 118 de 120 comparaciones).
  - **Exceso sobre las etiquetas:** en c3 es de +0,17 [0,14, 0,21]. En c4 no se detecta exceso sobre lo que se predice solo con las etiquetas de la tarea del donante: +0,03 [−0,01, 0,06].
  - **Stitching real con la blanqueada:** 0,45 frente a 0,34 en c4, aunque el donante entrenado tiene algo menos de contenido. Eso no lo explica el contenido.
  - **Un autoencoder con la misma CNN, entrenado en CelebA sin etiquetas, tiene buena parte de esa separación** (sección 9; 3 semillas). Con Procrustes cubre unos dos tercios de la distancia entre la red sin entrenar y los especialistas, y en el stitching blanqueado es el mejor donante (0,53 en c4). Lo compartido viene sobre todo de estar entrenadas con los mismos datos, y en menor parte de la tarea. Falta separar "representar caras" de "reconstruir píxeles".
- **Anexos (exploraciones abiertas):**
  - E8 separa en 3D Shapes la geometría de cada red en mundo y resto. Con un modelo del mundo flexible (E8b), las redes comparten deformaciones locales del manifold en las capas bajas, incluida una red sin entrenar, y entre tareas distintas no comparten nada en las profundas.
  - E9 compara redes por la métrica que inducen sobre el manifold de los datos. En 3D Shapes predice peor que el contenido del donante y necesita conocer los factores. En CelebA, sin etiquetas (con caras vecinas), predice la transferencia con Procrustes en c1-c3 casi tanto como el contenido, porque reconoce a los malos donantes (red sin entrenar, autoencoder) que CKA no ve. CKA gana en c4 y emb.

## 1. Semillas

Se entrenaron `forma_s2`, `color_s2`, `escala_orient_s1` y `escala_orient_s2` (100% en su factor). Con ellas hay tres zoos independientes de especialistas CNN, uno por semilla. Se repitieron E3 (a la misma profundidad, sin MLP) y E3b (stitching real con 10 receptores) con los 15 modelos.

![Semillas y controles](../hub/salidas/figuras/e3_semillas.png)

| Tareas distintas (66 pares) | Procrustes | Blanqueada | Ridge / afín |
|---|---|---|---|
| Sondas, c3 | 0,23 ± 0,02 | **0,58 ± 0,00** | 0,57 ± 0,01 |
| Sondas, c4 | 0,02 ± 0,00 | **0,55 ± 0,01** | 0,39 ± 0,01 |
| Stitching real, c3 | 0,06 ± 0,02 | **0,29 ± 0,02** | 0,17 ± 0,03 |
| Stitching real, c4 | 0,02 ± 0,01 | **0,26 ± 0,01** | 0,20 ± 0,03 |

(Media ± desviación entre los tres zoos. La desviación entre pares es mucho mayor, 0,2-0,27.)

Con la misma tarea, la blanqueada da 0,99 (otra semilla) y 0,97 (otra arquitectura) en c3, frente a 0,96 y 0,68 con Procrustes. Detalle en [R2_semillas_y_controles.md](../hub/notas/R2_semillas_y_controles.md).

## 2. Controles: red sin entrenar y autoencoder

- **Red sin entrenar:** la CNN con pesos iniciales. En c4 permite leer el tono del objeto al 0,97 y la forma al 0,84.
- **Autoencoder:** el `ConvAutoencoder64` de `main` entrenado por la compañera (`checkpoints/best_modelautoencoder.pt`). Tiene muchos canales muertos (94 de 128 en c3), así que ahora `k` se limita al rango numérico. Los modelos de ayer tienen rango completo y no cambian.

| Donante → especialistas (blanqueada, c4) | Sondas | Stitching real |
|---|---|---|
| Especialista de otra tarea | 0,50 | 0,24 |
| **Red sin entrenar** | **0,72** | **0,45** |
| **Autoencoder** | **0,85** | **0,54** |
| SimCLR | 0,74 | 0,49 |
| ResNet con etiquetas aleatorias | 0,43 | 0,26 |

**Lectura (3D Shapes).** Un especialista descarta lo que no es su tarea (E2). Una red sin entrenar y un autoencoder lo conservan todo, y un mapa lineal blanqueado lo reubica donde el receptor lo lee. Por tanto:

1. **La transferencia blanqueada con sondas, por sí sola, no es una medida de convergencia** entre redes: una red aleatoria no comparte nada aprendido con el especialista y se cose mejor. Lo que sí aporta algo es comparar con el control. En CelebA, Procrustes y el stitching real separan a los entrenados de la red sin entrenar (sección 8).
2. Lo que sí queda en pie es el resultado funcional: **ponderar por varianza (Procrustes) oculta información que existe**. Con la red sin entrenar, Procrustes da 0,19 y la blanqueada 0,72.
3. Para cualquier afirmación sobre representaciones compartidas, el control de la red sin entrenar tiene que estar en todas las tablas.

## 3. Del Procrustes a la blanqueada, por pasos

Mapa intermedio: cada componente PCA se divide por σ^β antes de la rotación (β = 0 es Procrustes, β = 1 la blanqueada). Con los 8 modelos de ayer, a la misma profundidad:

| Tareas distintas | β = 0 (Procrustes) | 0,25 | 0,5 | 0,75 | 1 (blanqueada) |
|---|---|---|---|---|---|
| c3 | 0,22 | 0,31 | 0,44 | 0,55 | 0,56 |
| c4 | 0,02 | 0,05 | 0,18 | 0,46 | 0,52 |
| emb | 0,00 | 0,01 | 0,05 | 0,21 | 0,27 |
| SSIM del decoder (c3, todos los pares) | 0,46 | 0,52 | 0,59 | 0,65 | 0,66 |

La subida es monótona de β = 0 a 0,75 en todas las categorías. Entre 0,75 y 1 se estanca o baja un poco en algunas: β = 0,75 ya da casi todo, y a veces algo más que la blanqueada completa (por ejemplo especialista → SimCLR en emb: 0,36 frente a 0,29). Resumen en `hub/salidas/resultados/e3_blanqueo_parcial_resumen.csv`.

## 4. Detección de capas con puntuaciones blanqueadas

| Puntuación sin etiquetas | Spearman con la transferencia blanqueada | Acierto eligiendo capas con ella |
|---|---|---|
| CKA (ayer) | 0,21 | 0,39 |
| **Retrieval en el espacio blanqueado** | **0,38** | **0,52** |
| CCA top-10 validada | 0,35 | 0,36 |
| Al azar / oráculo | | 0,45 / 0,71 |

Es la única puntuación que supera a elegir al azar, pero sigue lejos del oráculo. Las correlaciones canónicas siguen eligiendo c1. Ver [E4b](../hub/notas/E4b_deteccion_blanqueada.md).

## 5. Revisión bibliográfica

Detalle y enlaces en [revision_bibliografica.md](../hub/notas/revision_bibliografica.md).

- **Williams et al. (2021)**, métricas de forma generalizadas: blanqueado parcial con α seguido de rotación. La blanqueada es su α = 0 (CCA) y Plato's Key su α = 1. No encontramos que comparen α por su capacidad de traducir ni por su función.
- **Ding et al. (2021):** CKA no detecta cambios fuera de las ~10 primeras componentes principales. Es nuestra E2 (sonda alta con CKA bajo).
- **Csiszárik et al. (2021):** la similitud (CKA/CCA) no predice el rendimiento del stitching. Es nuestra E4.
- **Maiorca et al. (2023):** traducen espacios latentes con Procrustes tras estandarizar cada coordenada (sin decorrelar); es un punto intermedio entre nuestros dos mapas.
- **Sin pares:** Gromov-Wasserstein (Alvarez-Melis y Jaakkola, 2018), Wasserstein-Procrustes (Grave et al., 2019) y vec2vec (Jha et al., 2025).

**Lo que queda como aportación:** el banco controlado con verdad terreno; la comparación funcional de α = 0 frente a α = 1 como *mapa* (sondas, stitching real, decoder, forja y recorridos); la explicación de por qué Procrustes falla; la corrección a Plato's Key en visión; y el control de la red sin entrenar, que acota qué significa "transferir".

## 6. E6: recorridos del manifold

Recorridos reales que cambian un solo factor (40 por factor, 5 factores), traducidos de A a B con cada mapa. Detalle en [E6](../hub/notas/E6_recorridos.md).

![Recorrido decodificado](../hub/salidas/figuras/e6_recorrido_decodificado.png)

| Tareas distintas, c3 (14 pares) | Procrustes | Blanqueada | Ridge |
|---|---|---|---|
| Factor recorrido leído bien | 0,49 | **0,71** | 0,70 |
| Resto de factores leídos bien | 0,53 | **0,74** | 0,73 |
| Longitud relativa del recorrido (real = 1) | 1,65 | 1,85 | **1,09** |
| Distancia al manifold de B (vecinos típicos) | 2,7 | 1,7 | 1,4 |
| SSIM de lo decodificado | 0,39 | 0,62 | 0,63 |

- En c3 la blanqueada conserva el recorrido. En la figura, `color_s0 → r18_simclr` reproduce los 10 tonos en orden, y con Procrustes la imagen se deshace.
- **El blanqueado amplifica ruido:** el recorrido mapeado es más largo y quebrado (×7,7 de longitud en c4). Ridge encoge y da recorridos suaves con la misma lectura. El blanqueado parcial (β ≈ 0,75) debería ser el término medio; no se ha probado en E6.
- **La distancia al manifold de B indica fiabilidad, pero solo moderadamente** (Spearman con el SSIM de −0,4).
- Más allá de c3, los recorridos entre tareas distintas se rompen con cualquier mapa: el especialista ya descartó el factor.

![Trayectorias](../hub/salidas/figuras/e6_trayectorias.png)

## 7. E7: variante no emparejada

A y B ven imágenes distintas, sin parejas. Se probaron Gromov-Wasserstein (distancias euclídeas y geodésicas) y Wasserstein-Procrustes, en PCA sin blanquear y blanqueado, con k = 8, 32 y 128, en c3 y c4. Detalle en [E7](../hub/notas/E7_no_emparejada.md).

- **Control positivo (el mismo modelo con imágenes distintas):** GW + Wasserstein-Procrustes recupera la rotación emparejada (0,92-1,00).
- **Entre modelos distintos falla**, incluso con la misma tarea y otra semilla. Solo hay aciertos parciales con k = 8: `forma_s0 → forma_s1` en c3 da 0,83 (emparejada, 0,82) y `r18_forma → forma_s0` da 0,35 (emparejada, 0,41).
- **Motivo: simetría.** En c4, `forma_s0 → forma_s1` da −0,33 exacto: GW empareja bien los 4 grupos de forma, pero con la permutación equivocada (acierto 0). Con factores equiprobables y grupos iguales, la geometría no puede distinguir una forma de otra.
- **Blanquear empeora el problema sin pares:** en el espacio blanqueado la nube es casi isótropa y no queda estructura que emparejar (incluso el mismo modelo falla con k = 128). La idea de ayer de intentarlo sobre los espacios blanqueados no funciona.
- Para seguir haría falta romper la simetría con unas pocas anclas emparejadas (semi-supervisado).

## 8. Piloto en CelebA con la red sin entrenar

¿Se repite en datos reales que una red sin entrenar sea tan buen donante como un especialista? Si los entrenados se separan del control, hay una segunda historia; si no, la de 3D Shapes se refuerza. Detalle en [CelebA_piloto.md](../hub/notas/CelebA_piloto.md).

- **Montaje:** CelebA a 64×64 (espejo de HF `tpremoli/CelebA-attrs`): 54.257 caras de entrenamiento y, de la validación oficial, 10.000 anclas y 9.962 de evaluación. Misma CNN, 5 épocas.
- **Especialistas** (acierto balanceado de 0,75-0,96): pelo (6 atributos), boca (3), género y edad (2) y accesorios (2), con dos semillas cada uno. Más 3 redes sin entrenar.
- **Medidas:** retención con acierto balanceado (ver "Métrica" al principio). Dos referencias:
  - **contenido del donante:** la sonda del propio donante para los atributos del receptor;
  - **solo etiquetas:** cuánto se predicen los atributos del receptor solo con las etiquetas de la tarea del donante (p. ej., hombre → canoso).
- **Ejecución:** primero un piloto con una semilla (35 min, en `salidas_celeba/`) y luego la repetición con las semillas añadidas (13 min, en `salidas_celeba_semillas/`). Las cifras de abajo son de la repetición, con intervalos bootstrap sobre pares (algo optimistas: los pares comparten modelos).

![CelebA: transferencia](../hub/salidas_celeba_semillas/figuras/celeba_transferencia.png)

| Donante → especialista | Contenido del donante | Solo etiquetas | Procrustes | Blanqueada | Stitching: Procrustes | Stitching: blanqueada |
|---|---|---|---|---|---|---|
| Otra tarea, c3 (48 pares) | 0,71 | 0,27 | **0,45 [0,41, 0,48]** | 0,62 | **0,38** | **0,57** |
| Sin entrenar, c3 (24 pares) | 0,57 | – | 0,15 [0,11, 0,19] | 0,48 | 0,16 | 0,45 |
| Otra tarea, c4 | 0,60 | 0,25 | **0,28 [0,24, 0,32]** | 0,57 | **0,23** | **0,45** |
| Sin entrenar, c4 | 0,63 | – | 0,09 [0,08, 0,11] | 0,57 | 0,03 | 0,34 |

1. **Los entrenados ganan al control** en 118 de 120 comparaciones (receptor × capa × red sin entrenar) con Procrustes y en 95 de 120 con la blanqueada. En el stitching real ganan en 71 de 72 y en 64 de 72. Las tres redes sin entrenar dan casi lo mismo (Procrustes en c4: 0,08, 0,10 y 0,09).
2. **Con sondas, la blanqueada sigue al contenido del donante.** Transfiere casi todo lo que hay (0,57 de 0,60 en c4) y en c4 empata con la red sin entrenar.
3. **Procrustes separa:** las redes entrenadas con caras comparten direcciones de mucha varianza; la red sin entrenar no.
4. **El stitching real con la blanqueada también separa, y no por el contenido.** En c4 da 0,45 frente a 0,34, aunque el donante entrenado tiene algo menos de contenido (0,60 frente a 0,63). Por capas, gana en 24 de 24 comparaciones en c2, 24 de 24 en c3 y 16 de 24 en c4. Coser dentro de la red pide algo más que tener la información: que llegue en una forma que las capas siguientes del receptor sepan usar. Ahí los entrenados se parecen más entre sí.
5. **En c4 no se detecta exceso sobre las etiquetas.** Procrustes supera a solo etiquetas en +0,03 [−0,01, 0,06], positivo en 31 de 48 pares. Por ejemplo, `genero_edad → pelo` da 0,44 con Procrustes y 0,45 solo con las etiquetas. Eso no prueba que todo sea correlación entre atributos: con este tamaño no se distingue un exceso pequeño de cero.
6. **En c3 hay estructura compartida más allá de las etiquetas:** +0,17 [0,14, 0,21], positivo en 44 de 48 pares.

| c4, donante → especialista | 3D Shapes: otra tarea | 3D Shapes: sin entrenar | CelebA: otra tarea | CelebA: sin entrenar |
|---|---|---|---|---|
| Procrustes (sondas) | 0,02 | **0,19** | **0,28** | 0,09 |
| Blanqueada (sondas) | 0,50 | **0,72** | 0,57 | 0,57 |
| Stitching: blanqueada | 0,24 | **0,45** | **0,45** | 0,34 |

La lectura conjunta de CelebA, con el control del autoencoder, está al final de la sección 9.

## 9. CelebA: autoencoder como control y exceso sobre las etiquetas

¿Los especialistas de CelebA se parecen entre sí por su tarea o por haber visto caras? Para separarlo se entrenaron **tres autoencoders con la misma CNN** (`Encoder` más `Decoder`, 5 épocas, sin etiquetas, semillas 0-2). Así no se mezclan objetivo y arquitectura, como pasaba con el autoencoder de 3D Shapes. Config `config_celeba_ae_semillas.yaml`, salidas en `salidas_celeba_ae_semillas/` (la primera prueba, con un solo autoencoder, está en `salidas_celeba_ae/`). El decoder daba NaN en float16, así que el autoencoder se entrena en float32.

| Donante → especialista | Contenido | Procrustes, c3 | Procrustes, c4 | Stitching Procrustes, c4 | Stitching blanqueada, c4 |
|---|---|---|---|---|---|
| Especialista de otra tarea (48 pares) | 0,60-0,71 | **0,45 [0,41, 0,48]** | **0,28 [0,24, 0,32]** | **0,23 [0,19, 0,28]** | 0,45 [0,41, 0,50] |
| Autoencoder (3 semillas, 24 pares) | 0,66-0,69 | 0,34 [0,30, 0,38] | 0,22 [0,20, 0,24] | 0,14 [0,10, 0,17] | **0,53 [0,48, 0,58]** |
| Red sin entrenar (3 semillas, 24 pares) | 0,57-0,63 | 0,15 [0,11, 0,19] | 0,09 [0,08, 0,11] | 0,03 [0,02, 0,04] | 0,34 [0,28, 0,40] |

Las tres semillas dan lo mismo que el primer autoencoder (0,34 y 0,22 con Procrustes, frente a 0,34 y 0,22).

- **Con Procrustes, el autoencoder cubre unos dos tercios de la distancia** entre la red sin entrenar y los especialistas: el 63% en c3 y el 68% en c4. La mayor parte de las direcciones de mucha varianza compartidas no necesita una tarea de atributos. El resto sí parece venir de las tareas.
- **En el stitching blanqueado, el autoencoder es el mejor donante** (0,53 frente a 0,45 de los especialistas en c4; los intervalos se tocan por poco). Lo que en la sección 8 parecía propio de los especialistas lo tiene también una red sin tarea.

**Exceso sobre las etiquetas, medido de otra forma** (`celeba_exceso.py`). Para cada receptor y cada grupo de etiquetas de otra tarea:

1. se ajusta una regresión logística con solo esas etiquetas;
2. se ajusta otra con esas etiquetas más lo que la sonda del receptor lee en el donante mapeado;
3. las dos se ajustan en una mitad de la evaluación y se miden en la otra.

La ganancia de la segunda sobre la primera se compara entre donantes, con las **mismas etiquetas**: un especialista de esa tarea, la red sin entrenar o el autoencoder.

| Ganancia sobre solo etiquetas (Procrustes) | c2 | c3 | c4 |
|---|---|---|---|
| Especialista de la tarea de las etiquetas | **0,34** | 0,27 | 0,16 |
| Autoencoder (media de 3) | 0,27 | **0,28** | **0,20** |
| Red sin entrenar | 0,25 | 0,20 | 0,12 |

- **Todos los donantes añaden algo a las etiquetas,** porque esta prueba también recalibra la lectura. Lo que importa es la diferencia entre donantes.
- **Los especialistas añaden más que la red sin entrenar en todas las capas, y el autoencoder los iguala o supera en c3 y c4.** En c2, en cambio, el especialista añade más (0,34 frente a 0,27). En las capas medias y profundas, lo que aporta un especialista más allá de las etiquetas de su tarea lo aporta también una red entrenada sin tarea.
- Con la blanqueada las diferencias son menores (c4: 0,38, 0,42 y 0,40) y siguen al contenido.

**Cautelas:**
- tres autoencoders y 5 épocas; los intervalos son bootstrap sobre pares (algo optimistas, porque los pares comparten modelos);
- la prueba del exceso usa un combinador lineal;
- **"haber aprendido caras" no está aislado:** el autoencoder puede compartir direcciones dominantes con los especialistas solo por estar entrenado a reconstruir píxeles (iluminación, color de fondo), no por representar caras. Para separarlo haría falta otro objetivo sin etiquetas que no reconstruya píxeles (por ejemplo, contrastivo).

**Lectura conjunta de CelebA (secciones 8 y 9).**
- **Las sondas con la blanqueada** miden sobre todo contenido, como en 3D Shapes: transfieren lo que el donante tiene, venga de donde venga.
- **Procrustes y el stitching real** separan a las redes entrenadas de la red sin entrenar. En la capa media esa separación va más allá de lo que explican las etiquetas; en c4 no se detecta exceso.
- **Gran parte de esa separación la tiene también un autoencoder sin tarea** (dos tercios con Procrustes y más que los especialistas en el stitching blanqueado, con 3 semillas). Lo que comparten las redes entrenadas en CelebA viene sobre todo de estar entrenadas con estos datos, y en menor parte de sus tareas. Si es "representar caras" o "reconstruir píxeles" está por separar.
- La lectura "la transferencia mide cuánta información conserva el donante" vale para la blanqueada con sondas. Con Procrustes y en el stitching real, en CelebA, hay algo más: una estructura compartida que una red sin entrenar no tiene.

## Cautelas

- **El autoencoder vio sin etiquetas el 70% de las anclas y de la evaluación** (se entrenó con el 70% de las 480.000 imágenes). Además, su arquitectura es distinta: compararlo con los especialistas mezcla objetivo y arquitectura.
- **Los recorridos de E6 usan imágenes del h5 completo:** ~21% pueden ser de entrenamiento de las CNN. Los modelos generalizan al 100%, pero no se ha separado.
- **El blanqueado parcial se probó solo con sondas** (E3), no en el stitching real ni en E6.
- **Sin MLP en la ronda 2.**
- **CelebA:**
  - un tercio del entrenamiento oficial y 5 épocas;
  - el control "solo etiquetas" es lineal (no cuenta interacciones entre atributos);
  - el espejo de HF es de terceros (no se ha comprobado su recorte, aunque las frecuencias de los atributos coinciden con las de CelebA);
  - comparar con 3D Shapes mezcla datos, número de clases y métrica.
- Siguen valiendo las cautelas de ayer sobre el juez y sobre la sonda del receptor.

## Registro de lo realizado

1. **Código nuevo:**
   - `config_ronda2.yaml`;
   - `AutoencoderCapas` en `comun.py` (y como donante en E3b);
   - `mapas.rango`;
   - el mapa `blanqueo_β`;
   - opciones `--salida` en E2 y E3b y `--misma_capa` en E3;
   - scripts `e3_semillas.py`, `e4b_deteccion_blanqueada.py`, `e6_recorridos.py` y `e7_no_emparejada.py`;
   - CelebA: `config_celeba.yaml`, `config_celeba_semillas.yaml`, `config_celeba_ae.yaml`, `celeba_preparar.py`, `celeba_modelos.py` (ahora también entrena autoencoders), `celeba_contenido.py`, `celeba_transferencia.py`, `celeba_intervalos.py` y `celeba_exceso.py`;
   - `e8_platon.py`, `e9_metrica_inducida.py` (los vecindarios de E9 quedan en `salidas/datos/vecindarios_m400.npz`), `e9_comprobaciones.py`, `e9_celeba.py` y `e8b_mundo_flexible.py`;
   - `config_celeba_ae_semillas.yaml` (tres autoencoders).

   Las cadenas de ejecución están en `hub/salidas/logs/cadena_ronda2.sh`.
2. **Tiempos:** E1 11 min, E2 2 min (más 2 de los controles), E3 8 min, E3b 13 min, E6 10 min, E7 24 min, blanqueado parcial 4 min, E4b menos de 1 min, piloto de CelebA 35 min y su repetición con semillas 13 min. Autoencoder de CelebA con sondas, exceso y transferencia, unos 35 min. E8, 15 s; E9, 2 min. Tres autoencoders con todo el análisis y E9 en CelebA, unos 50 min.
3. **Problemas encontrados y resueltos:**
   - división por cero al blanquear capas con canales muertos (autoencoder, red sin entrenar): se limita `k` al rango numérico;
   - la lectura de imágenes sueltas del h5 era lenta: se lee por bloques y se guarda en caché;
   - en el piloto de CelebA, la extracción de la red sin entrenar falló por falta de espacio en C: y se repitió;
   - el autoencoder de CelebA daba NaN con precisión mixta (comprobado: en float32 la pérdida baja normal); se entrena en float32.
4. **Resultados nuevos con otro nombre:** no se sobrescribió ningún resultado de ayer. Los únicos archivos rehechos son las etiquetas por split, idénticas a las de ayer.
5. **Sin commits.**

## Siguientes pasos

1. **Hablar con la tutora** con los dos documentos. El control de la red sin entrenar cambia cómo hay que plantear la pregunta del TFG. De "¿convergen las redes?" pasa a "¿qué información conservan, qué mapa la reubica y qué parte de la transferencia supera al control?". En 3D Shapes no la supera; en CelebA sí, con Procrustes y en el stitching real.
2. **Blanqueado parcial (β ≈ 0,75) en el stitching real y en E6:** podría quedarse con la lectura de la blanqueada sin su ruido.
3. **Normalizar la transferencia por el contenido del donante:** retención respecto a la sonda del propio donante en el factor del receptor. Así se separaría "cuánto hay" de "cuánto se reubica".
4. **E7 semi-supervisado:** GW con 10-50 anclas emparejadas para romper la simetría.
5. **Leer el post original de Plato's Key** antes de citar sus cifras.
6. **CelebA:**
   - medir el exceso sobre las etiquetas sin depender de la sonda (p. ej., quitar del receptor las direcciones que predicen las etiquetas del donante);
   - ~~un autoencoder entrenado en CelebA como segundo control~~ (hecho, sección 9); la repetición con 3 semillas está en curso;
   - separar "representar caras" de "reconstruir píxeles" con un objetivo sin etiquetas que no reconstruya (contrastivo).
7. **E9 en CelebA:** ~~probar vecindarios sin etiquetas~~ (hecho, anexo B.4). Siguiente: variar los vecindarios (número de vecinos, espacio en el que se buscan) y combinar la métrica con CKA según la capa, validándolo en pares que no se usen para elegir.
8. **Trabajo futuro:** seguir la métrica inducida durante el entrenamiento, con checkpoints intermedios.

# Anexos

E8 y E9 son exploraciones abiertas en esta ronda. La historia principal (qué mapa reubica la información y qué parte de la transferencia supera al control) se entiende sin ellas.

## Anexo A. E8: ¿hacia qué convergen las redes, hacia el mundo o hacia algo compartido?

En 3D Shapes se conoce el mundo (los seis factores). Para 1.500 imágenes de evaluación se explicaron las distancias en cada red con las distancias en cada factor (tonos circulares), y se comparó entre redes lo que el mundo explica y lo que no. Script `e8_platon.py`, resultados `e8_*.csv`.

- **La geometría global de las redes se explica poco con una suma de distancias por factor:**
  - R² de 0,04 a 0,38 con la geometría cruda, salvo el latente del autoencoder (0,63);
  - frente a 0,86 de los píxeles.
- **Lo que comparten las redes está casi todo en el residuo:** el parecido entre residuos es casi igual al parecido total, y el residuo apenas se parece al de los píxeles (≤ 0,12).
- **Pero la pregunta estaba mal planteada para 3D Shapes.** Cada imagen está determinada por sus factores, así que todo lo que calcula una red es función del mundo. El "residuo" no es algo ajeno al mundo, sino una deformación no aditiva de su geometría (saturaciones, interacciones entre factores), y esa deformación es lo que comparten. Para separar "mundo" de "sesgo" haría falta un conjunto con variación que no esté en los factores.
- **Circularidad del tono:** el autoencoder ordena los 10 tonos del objeto como un círculo (0,32-0,43, circular menos lineal), y los especialistas de color algo menos (0,1-0,3). La red sin entrenar apenas lo hace (≈ 0,05).

**E8b: con un modelo del mundo flexible** (`e8b_mundo_flexible.py`, resultados `e8b_*.csv`).

Para arreglar el planteamiento, el mundo se modela como *cualquier* función de las diferencias entre factores: la distancia media de los demás pares con la misma combinación de diferencias (49.895 combinaciones; se deja fuera el propio par). Lo que este modelo no explica depende de dónde están las imágenes en el mundo, no de cuánto difieren: son deformaciones locales del manifold.

| Parecido entre redes en lo que el mundo flexible no explica (geometría cruda) | c1 | c2 | c3 | c4 | emb |
|---|---|---|---|---|---|
| Especialistas, tareas distintas | 0,83 | 0,43 | 0,13 | 0,03 | 0,02 |
| Especialistas, misma tarea | 0,87 | 0,68 | 0,57 | 0,31 | 0,43 |
| Especialista / red sin entrenar | 0,75 | 0,37 | 0,13 | −0,02 | 0,00 |
| Autoencoder / ResNet con etiquetas aleatorias | 0,89 | 0,76 | 0,70 | 0,52 | 0,09 |

- **El mundo flexible explica el 92% de la geometría de los píxeles, pero solo el 10-40% de la de las redes en c1-c3.** Su geometría depende sobre todo de dónde se está en el manifold.
- **En las capas bajas todas las redes comparten esas deformaciones locales,** incluida la red sin entrenar, y solo en parte son las de los píxeles (0,15-0,31). Vienen de la arquitectura, no del aprendizaje.
- **En c4 y emb, entre tareas distintas, no comparten nada** más allá del mundo homogéneo. Sí las comparten las redes de la misma tarea, y el autoencoder con la ResNet de etiquetas aleatorias en c4.

## Anexo B. E9: la métrica que cada red induce sobre el manifold del mundo

**Idea.**
- El mundo de 3D Shapes es un manifold conocido. En 400 puntos se cargaron del h5 las imágenes reales vecinas: un paso adelante y otro atrás en cada uno de los 5 factores continuos.
- Con ellas, en cada red y en cada punto, sale la matriz J (en qué vector se convierte cada movimiento del mundo) y **G = JᵀJ (5×5): la métrica que la red induce sobre el mundo**.
- G no cambia si se rota la red, así que se compara entre redes **sin ajustar ningún mapa**.

Script `e9_metrica_inducida.py`, resultados `e9_*.csv`, figura `e9_metrica_inducida.png`.

![E9](../hub/salidas/figuras/e9_metrica_inducida.png)

**1. ¿Predice la transferencia?** Spearman con la retención de E3 (ronda 2, a la misma profundidad, 182 pares por capa). Comprobaciones en `e9_comprobaciones.py`.

| Transferencia blanqueada | c1 | c2 | c3 | c4 | emb | Todas |
|---|---|---|---|---|---|---|
| **Contenido del donante** (su sonda para los factores del receptor) | **0,55** | **0,87** | **0,93** | **0,90** | **0,83** | **0,80** |
| Parecido de las métricas (blanqueadas) | 0,21 | 0,42 | 0,63 | 0,68 | 0,65 | 0,44 |
| Parecido de las métricas (crudas) | 0,06 | 0,25 | 0,45 | 0,57 | 0,50 | 0,27 |
| CKA | 0,12 | 0,31 | 0,41 | 0,57 | 0,62 | 0,33 |
| Retrieval blanqueado (E4b) | 0,23 | 0,44 | 0,52 | 0,52 | 0,57 | 0,29 |
| G blanqueada, descontando el contenido (parcial) | 0,26 | 0,61 | 0,61 | 0,33 | 0,32 | 0,02 |
| CKA, descontando el contenido (parcial) | 0,11 | 0,21 | 0,27 | −0,32 | −0,17 | −0,23 |

- **La línea base que importa es el contenido del donante, y gana con diferencia.** Es coherente con la tesis principal: la transferencia blanqueada sigue a cuánta información conserva el donante.
- **Descontado el contenido, a G le queda algo dentro de cada capa** (parcial de 0,26 a 0,61, por encima de CKA en todas). Sumando todas las capas no queda nada (0,02).
- Solo entre especialistas de tareas distintas (66 pares por capa) el contenido llega a 0,99 en c3 y G no añade nada (parcial 0,08). En c4, en cambio, le queda bastante (0,75).
- **Con Procrustes, CKA es mejor en las capas profundas también frente a la métrica cruda** (c4: 0,85 frente a 0,53), así que no era un artefacto de usar la blanqueada.
- **No sirve para elegir capa:** elegir para cada par la capa con la puntuación más alta acierta la mejor en el 27% de los casos, igual que CKA y el retrieval.
- **No compiten en igualdad.** G necesita saber qué imágenes son vecinas en cada factor, y CKA no necesita nada. El contenido del donante necesita además las etiquetas del receptor.

**2. Qué redes inducen métricas parecidas** (parecido de G, geometría cruda):

| c4 | Parecido de las métricas | Acuerdo local (dónde se estira el mundo) |
|---|---|---|
| Especialistas, misma tarea | 0,67 | 0,26 |
| Especialistas, tareas distintas | 0,23 | 0,11 |
| Autoencoder / ResNet con etiquetas aleatorias | **0,86** | 0,34 |
| ResNet con etiquetas aleatorias / red sin entrenar | **0,79** | 0,29 |
| Autoencoder / red sin entrenar | **0,74** | 0,30 |
| Cualquier red / píxeles | 0,42 | 0,25 |

- **Tres redes sin una tarea sobre los factores** (el autoencoder de la compañera, la ResNet18 con etiquetas aleatorias y la CNN sin entrenar) inducen métricas parecidas entre sí y distintas de la de los píxeles. Los especialistas se separan porque estiran su factor y aplastan el resto.
- **No se llama a esto convergencia,** porque el grupo incluye una red sin entrenar: una métrica parecida no implica nada aprendido en común.
- **Tampoco es "conservar toda la información":** la ResNet con etiquetas aleatorias es peor donante que un especialista (0,43 frente a 0,50, sección 2) y aun así induce una métrica parecida a la del autoencoder. Es otro indicio de que G y el contenido miden cosas distintas.

**3. Parecido a la métrica del mundo.** La métrica "del mundo" se define como la isótropa en las coordenadas de los factores: todos los factores igual de largos y ortogonales. Pero cuánto vale un paso de cada factor es una convención. Se probaron dos: un paso = 1 (la de E9) y todo el rango del factor = 1.

| Parecido a la métrica del mundo | Un paso = 1 | Todo el rango = 1 |
|---|---|---|
| Píxeles | 0,78 | 0,77 |
| Autoencoder, emb | 0,92 | 0,93 |
| ResNet con etiquetas aleatorias, emb | 0,86 | 0,86 |
| Red sin entrenar, c4 / emb | 0,61 / 0,60 | 0,61 / 0,60 |
| Especialistas, c4 | 0,46-0,63 | 0,46-0,55 |

- Con estas dos convenciones el orden no cambia. Pero se parecen entre sí (los factores tienen entre 8 y 15 valores), así que eso no prueba que sea robusto: con unidades perceptivas, por ejemplo, podría cambiar.
- La red sin entrenar queda por debajo de los píxeles en todas las capas.
- Con la geometría blanqueada todas suben a 0,7-0,93, en parte porque el blanqueo tiende a igualar las direcciones.

**4. Sin etiquetas, en CelebA** (`e9_celeba.py`; config `config_celeba_ae_semillas.yaml`).

En CelebA no hay factores. Se probaron dos vecindarios sin etiquetas alrededor de 400 caras de evaluación:
- **transformaciones:** un paso atrás y otro adelante en brillo, contraste, desplazamiento (2 píxeles), rotación (5°) y zoom (5%);
- **vecinos:** las 8 caras reales más cercanas en píxeles; sus diferencias son direcciones tangentes al manifold de los datos.

Se comparó con la transferencia real de CelebA (sondas y stitching), con el contenido del donante como línea base. Hay 96 pares por capa: receptor especialista y donante de otra tarea, sin entrenar o autoencoder; se excluye la misma tarea.

| Transferencia con Procrustes (sondas) | c1 | c2 | c3 | c4 | emb |
|---|---|---|---|---|---|
| Contenido del donante (usa etiquetas) | **0,81** | **0,83** | 0,79 | 0,19 | 0,65 |
| **Métrica con vecinos, cruda (sin etiquetas)** | 0,70 | 0,68 | **0,83** | 0,16 | 0,31 |
| Métrica con transformaciones, cruda | 0,40 | 0,64 | 0,71 | 0,47 | 0,44 |
| CKA | 0,06 | 0,10 | 0,12 | **0,73** | **0,79** |
| Métrica con vecinos, descontando el contenido | 0,61 | 0,43 | 0,72 | 0,07 | −0,08 |

- **Hasta c3, la métrica sin etiquetas predice la transferencia con Procrustes casi tanto como el contenido del donante** (en c3, algo más: 0,83 frente a 0,79). Además aporta información que el contenido no tiene (parcial 0,43-0,72). En 3D Shapes, descontado el contenido, no quedaba nada.
- **Lo que detecta es el tipo de donante.** La red sin entrenar y el autoencoder transfieren poco con Procrustes, y la métrica lo ve: en c3 da 0,48 entre la red sin entrenar y un especialista, frente a 0,80 entre especialistas de tareas distintas. CKA no lo ve, e incluso puntúa a la red sin entrenar como más parecida (0,41 frente a 0,35).
- **Dentro de un mismo tipo de donante no gana a CKA.** Entre especialistas de tareas distintas (48 pares), en c3 da 0,58, frente a 0,71 de CKA y 0,92 del contenido.
- **En c4 y emb gana CKA,** y ahí el contenido tampoco predice (0,19). La transferencia con Procrustes en las capas profundas depende de otra cosa, seguramente de las direcciones de mucha varianza que comparten las redes, que es justo lo que mide CKA.
- **Con la transferencia blanqueada gana el contenido** (0,64-0,92), como en 3D Shapes. Las métricas quedan entre 0,27 y 0,61.
- **En el stitching real con Procrustes** pasa lo mismo: la métrica con transformaciones va por delante en c2-c3 (0,58 y 0,66, frente a 0,72 y 0,55 del contenido y ≈ 0 de CKA), y CKA gana en c4 (0,79).
- **Al revés que en 3D Shapes, aquí funciona mejor la métrica cruda que la blanqueada,** que en c4 llega a ser negativa. Con vecindarios que no son factores, blanquear amplifica direcciones de poca varianza que no tienen por qué importar.
- **Los tres autoencoders inducen casi la misma métrica** (0,99) y tienen casi el mismo CKA (0,99). Entre semillas convergen más que los especialistas de la misma tarea (0,91 y 0,65).

**Variantes y combinación** (`e9_celeba.py --k_vecinos --reduccion --sufijo`; resultados `e9_prediccion_resumen_k4/_k8/_k16/_px8.csv`):
- **Con 4, 8 o 16 vecinos, y buscándolos a 8×8 o a 16×16,** la predicción en c1-c3 cambia ±0,02. En c4 varía más (0,02-0,24), pero ahí gana CKA de todos modos.
- **La media de rangos de la métrica y CKA, sin ajustar nada,** es la mejor puntuación sin etiquetas sumando todas las capas: 0,83 con la transferencia con Procrustes, frente a 0,80 de la métrica, 0,76 de CKA y 0,79 del contenido. Capa a capa queda entre las dos.

**Lectura.** Sin etiquetas y sin ajustar ningún mapa, la métrica inducida sobre caras vecinas distingue qué donantes sirven para Procrustes en las capas bajas y medias. Ahí CKA falla, sobre todo porque no separa una red sin entrenar de una entrenada. CKA es mejor en las capas profundas y entre redes del mismo tipo. Son complementarias, y ninguna sustituye al contenido del donante cuando se tienen etiquetas.

**Cautelas de esta parte:** los pares no son independientes (comparten modelos), así que no se dan intervalos para las correlaciones; la elección de vecindarios (8 vecinos en píxeles a 16×16, tamaños de las transformaciones) no se ha variado; un solo conjunto de datos.

**Lectura de E9.** En 3D Shapes, la métrica inducida recoge dentro de cada capa algo de la transferencia que el contenido no explica, pero el contenido predice mucho mejor y G necesita conocer los factores. En CelebA, sin etiquetas, predice la transferencia con Procrustes en las capas bajas y medias casi tanto como el contenido, sobre todo porque reconoce a los malos donantes que CKA no detecta. Sigue siendo exploratoria, pero ya no depende de conocer el mundo.

**Cautelas:**
- **Necesita conocer los factores** (los vecinos de cada punto).
- **Pasos finitos (una unidad de factor), no derivadas.**
- **Algunos puntos base pueden ser imágenes de entrenamiento** (como en E6).
- **400 puntos.**
