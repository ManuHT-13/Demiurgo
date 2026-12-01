# ¿Convergen las representaciones? Una respuesta a la hipótesis platónica en 3D Shapes

**Fecha:** 2026-12-01

## Respuesta corta

Con dos encoders ResNet-18 que solo difieren en el objetivo (clasificar la forma o SimCLR), en 3D Shapes:

- **Convergen en el *qué*:** los dos representan casi todos los factores del mundo, también los que su objetivo no pide, y se parecen igual de poco al mundo real (vecinos mutuos con los factores: 0,132 y 0,133).
- **Divergen en el *cómo*:** organizan el espacio de forma opuesta (colapso por formas en 3 direcciones frente a varianza repartida en 70), comparten muy pocos vecinos entre sí (0,047) y ninguna rotación lleva un embedding al otro (R² de 0,04).
- **Cada objetivo deja huella con sus invariancias:** el supervisado esconde los factores que no son la forma en direcciones de poca varianza; SimCLR pierde la orientación porque sus volteos horizontales la vuelven ambigua.
- **Las medidas habituales de convergencia no ven la información escondida:** los vecinos y CKA están dominados por las direcciones de mucha varianza. El jacobiano del decoder y las sondas lineales sí la ven.

Esto **no refuta** la hipótesis platónica, que espera la convergencia en modelos grandes y tareas generales, pero muestra que en modelos pequeños con tareas estrechas el objetivo decide más la geometría que el mundo.

## La pregunta

La hipótesis de la representación platónica (Huh, Cheung, Wang e Isola, 2024) propone que redes entrenadas con objetivos, datos y modalidades distintas tienden a **converger hacia una misma representación de la realidad**: una que refleja la estructura estadística del mundo que generó los datos. Según el artículo, la convergencia aumenta con la escala de los modelos y con la generalidad de su tarea. La miden comparando la **estructura de vecinos**: si dos imágenes son parecidas para un modelo, ¿lo son también para el otro?

3D Shapes permite algo que con datos naturales no se puede: **la realidad se conoce exactamente**. Cada imagen la generan 6 factores (color del suelo, de la pared y del objeto, tamaño, forma y orientación). Así que no solo se puede medir si dos modelos se parecen entre sí, sino también **cuánto se parece cada uno al mundo**.

## Cómo se pone a prueba

Dos encoders ResNet-18 con la misma arquitectura, las mismas 50.000 imágenes de entrenamiento y el mismo split, que solo difieren en el objetivo:

- **Supervisado:** clasificar la forma (4 clases). No se le pide nada sobre los otros 5 factores.
- **SimCLR:** distinguir cada imagen de las demás, siendo invariante a recortes, volteos, cambios de color y escala de grises.

Para cada uno se entrena un decoder sobre su embedding de `avgpool` (512 dimensiones), con la misma arquitectura y los mismos datos. Además, un segundo decoder del supervisado con otra semilla sirve de control: lo que difiera entre los dos decoders del mismo encoder no es atribuible al encoder.

Falta el tercer régimen, etiquetas aleatorias, por su coste de entrenamiento (2,5-4 h).

## Medidas, de más a menos directas

| Nivel | Medida | Usa decoder | Qué responde |
|---|---|---|---|
| Vecinos | Alineamiento por vecinos mutuos (k = 10) y CKA lineal, entre modelos y con los factores reales | No | La medida del artículo: ¿coinciden qué imágenes están cerca? |
| Contenido | Sondas lineales por factor | No | ¿Qué partes del mundo representa cada modelo? |
| Mapa entre modelos | R² de una rotación o un mapa afín de un embedding al otro | No | ¿Son la misma representación salvo un cambio de coordenadas? |
| Geometría | Dimensión intrínseca (TwoNN), PCA, neural collapse | No | ¿Cómo se organiza el espacio? |
| Uso por el decoder | Direcciones del jacobiano, poda, factores en la imagen | Sí | ¿Dónde está la información que se puede convertir en imagen? |
| Recorrido | Paseo corregido, geodésicas | Sí | ¿Cómo se conectan y curvan las regiones? |
| Jacobianos entre modelos | Error relativo de `J_B R` frente a `J_A` y ángulos entre espacios tangentes | Sí | ¿Varían las imágenes igual en los mismos puntos? |

Las medidas sin decoder son las más fiables para esta pregunta: el control con dos decoders del mismo encoder muestra que el decoder por sí solo cambia mucho el jacobiano (error relativo de 0,83 en una prueba pequeña).

## Resultados

Salvo que se indique otra cosa: 2.000 imágenes de validación para medir, 5.000 de train para ajustar sondas y alineaciones, y 100 imágenes para comparar jacobianos. Resultados en `results/manifold_walk/comparisons/v1_blend05/` y en la carpeta de cada modelo.

### 1. ¿Qué parte del mundo representa cada modelo?

Acierto de un clasificador lineal que lee cada factor del embedding (el azar es 1 / número de valores):

| Factor | Azar | Supervisado | SimCLR |
|---|---|---|---|
| Color del suelo | 0,10 | 0,51 | **0,77** |
| Color de la pared | 0,10 | **0,95** | 0,71 |
| Color del objeto | 0,10 | 0,62 | 0,63 |
| Tamaño | 0,125 | 0,73 | 0,78 |
| Forma | 0,25 | **1,00** | 0,89 |
| Orientación | 0,067 | **0,79** | 0,20 |

- **Los dos representan casi todo el mundo.** El supervisado, al que solo se le pidió la forma, lee el color de la pared al 95 % y la orientación al 79 %.
- **SimCLR conserva los colores** pese a sus cambios de tono y escala de grises. El cambio de tono es pequeño (±0,1 vueltas, del orden de la separación entre dos tonos de 3D Shapes), así que no los borra del todo.
- **SimCLR pierde la orientación** (0,20). Tiene una explicación directa: el volteo horizontal convierte un objeto girado +θ en uno girado −θ, así que el objetivo le pide no distinguirlos. Es una invariancia impuesta por diseño.

### 2. ¿Se parecen al mundo y entre sí?

| Pareja | Vecinos mutuos (k = 10) | Ídem con imágenes barajadas (azar) | CKA lineal | R² rotación | R² afín |
|---|---|---|---|---|---|
| Supervisado – mundo | 0,132 | 0,005 | 0,27 | — | — |
| SimCLR – mundo | 0,133 | 0,007 | 0,36 | — | — |
| **Supervisado – SimCLR** | **0,047** | 0,004 | 0,15 | 0,04 | 0,37 |

El "mundo" es la representación de los factores reales de cada imagen: los tonos en un círculo, el tamaño y la orientación en [0, 1] y la forma en *one-hot*, cada factor con el mismo peso.

- **Los dos se parecen al mundo por igual** (0,13 de vecinos compartidos, 25 veces el azar).
- **Pero se parecen entre sí bastante menos** (0,047). Si los dos fueran versiones ruidosas de una misma representación del mundo, se parecerían entre sí al menos tanto como cada uno al mundo. Lo que pasa es lo contrario: **cada uno captura aspectos distintos de la realidad**.
- **No son la misma representación con otras coordenadas:** una rotación explica el 4 % de un embedding a partir del otro, y un mapa afín, el 37 %.

### 3. ¿Cómo organizan el espacio?

| Medida | Supervisado | SimCLR |
|---|---|---|
| TwoNN (dimensión intrínseca) | 5,5 | 3,9 |
| Direcciones de PCA para el 95 % | **3** | **71** |
| NC1 (varianza intra / entre formas) | **0,02** | **19** |
| Parte de la varianza que separa las formas | 93 % | 5 % |
| Direcciones del jacobiano para el 95 % | 8 | 8 |
| Varianza de los datos en esas 8 direcciones | 0,3 % | 1,7 % |
| Poda mínima con direcciones del jacobiano / de PCA | 64 / 128 | 32 / 128 |
| MSE del decoder (imagen media: 0,122) | 0,063 | 0,056 |

- El supervisado **colapsa**: cada forma es un grupo compacto, y 3 direcciones bastan para separar las 4 (aunque no forman un tetraedro regular).
- SimCLR **reparte** la varianza en unas 70 direcciones y no organiza nada por forma.
- **En el supervisado, la información útil para la imagen está escondida:** con 16 direcciones, PCA reconstruye con un MSE de 0,108 y el jacobiano, con 0,078. En SimCLR está a la vista: 0,066 frente a 0,063.

### 4. ¿Las direcciones del jacobiano son del encoder o del decoder?

Control: mismo encoder supervisado, dos decoders de semillas distintas.

| Comparación | Ángulo medio entre las 8 direcciones del jacobiano | Entre las 3 de PCA |
|---|---|---|
| Supervisado, decoder 1 – decoder 2 | **8,9°** | 0° (mismo encoder) |
| Supervisado – SimCLR (tras rotación) | 77,8° | 52,1° |
| Rotación al azar (control) | 83-85° | 85-87° |

- **Las direcciones del jacobiano son del encoder:** dos decoders independientes encuentran casi el mismo subespacio. La coincidencia de "8 direcciones en ambos modelos" no se debe a que los decoders sean iguales.
- **Entre regímenes, esas direcciones no se corresponden** (78°, casi como al azar). Las de PCA, un poco (52°).

En cambio, el jacobiano **completo** sí depende mucho del decoder: entre los dos decoders del mismo encoder, el error relativo de `J_B R` frente a `J_A` es de 0,89 y los espacios tangentes en imagen forman 57°. Entre el supervisado y SimCLR, el error es de 1,0, igual que con una rotación al azar. Las comparaciones de jacobianos completos entre modelos no sirven con estos decoders: su suelo de ruido ya es demasiado alto.

### 5. Recorridos

- **Paseo corregido** (6 dimensiones locales): los planos tangentes locales ocupan, a lo largo del recorrido, unas 75 direcciones en el supervisado y unas 112 en SimCLR. El manifold de SimCLR es más curvo o más extenso, aunque tenga menor dimensión intrínseca.
- **Paseo corregido en SimCLR:** avanza sin pararse, pero se aleja mucho de los datos (16 distancias típicas en el paso 40, frente a 1,9 en el supervisado) y la imagen no cambia (LPIPS por paso de 0). Solo un 6-15 % de la sensibilidad del decoder está en el plano local de sus datos. En SimCLR, recorrer el plano de los datos no mueve la imagen.
- **Geodésicas:** en el supervisado, los caminos entre formas distintas cruzan siempre un hueco (el manifold está en islas, una por forma). En SimCLR, incluso la recta entre dos imágenes que solo difieren en un factor pasa a unas 10 distancias típicas de los demás datos, y las geodésicas que penalizan salir de los datos no encuentran un camino mejor. La distancia típica entre vecinos es parecida en los dos modelos (0,28 en SimCLR, 0,23 en el supervisado), así que no es un efecto de escala. Una explicación posible, sin comprobar, es la *uniformidad* del aprendizaje contrastivo (Wang e Isola, 2020): SimCLR reparte los embeddings por el espacio y sus vecinos no son los vecinos en factores. Por eso no se usan las geodésicas para comparar los modelos.

## Interpretación

**A favor de la hipótesis:**

- Los dos modelos representan casi todos los factores del mundo, también los que su tarea no exige. El supervisado guarda la orientación y el color de la pared aunque solo se le pidió la forma.
- Los dos se parecen al mundo por igual según la medida del artículo.

**En contra, para estos modelos:**

- Entre sí se parecen menos que cada uno al mundo, así que no convergen a una misma representación, sino a proyecciones distintas de la misma realidad.
- La geometría la decide el objetivo: colapso por clases en el supervisado, varianza repartida en SimCLR.
- Las invariancias del objetivo eliminan partes del mundo: el volteo borra la orientación en SimCLR. Es el argumento de los *metámeros* de Feather et al. (2023).

**Aportación metodológica:**

- Las medidas de convergencia basadas en vecinos o en CKA están dominadas por las direcciones de mucha varianza. En el supervisado, esas son las 3 de la forma, así que **no ven** que el modelo también guarda colores, tamaño y orientación. El jacobiano del decoder y las sondas lineales sí lo ven. Dos modelos pueden tener casi la misma información y parecer muy distintos con CKA, o al revés.
- 3D Shapes permite medir el parecido de cada modelo **con la realidad**, no solo entre modelos. Eso distingue "convergen entre sí" de "se acercan al mundo", que la hipótesis trata como lo mismo.

**Encaje con el artículo:** Huh et al. esperan la convergencia en modelos grandes, entrenados con datos y tareas generales. Aquí los modelos son pequeños y las tareas, estrechas, así que el resultado no la contradice: muestra en qué condiciones **todavía no** se da, y por qué.

## Cautelas

- **Dos regímenes y una semilla de cada encoder.** Las diferencias entre regímenes podrían ser en parte variabilidad entre entrenamientos. Falta el tercer régimen (etiquetas aleatorias) y repetir con otras semillas.
- **El SimCLR depende de sus aumentaciones.** Otro conjunto de aumentaciones (sin volteo, por ejemplo) conservaría la orientación. Un SimCLR sin volteo sería el control natural.
- **La representación del "mundo" es una elección:** cómo se codifica y se pesa cada factor cambia los números de vecinos y de CKA, aunque la comparación entre los dos modelos usa la misma.
- **Los decoders reconstruyen mal** (MSE 0,056-0,063). Las medidas que dependen de ellos (jacobiano, poda, recorridos) describen lo que estos decoders pueden convertir en imagen.
- **Las sondas son lineales:** un factor que no se lee linealmente puede estar representado de forma no lineal.

## Siguientes pasos

1. Encoder con etiquetas aleatorias (2,5-4 h) y su decoder, para el tercer régimen.
2. SimCLR sin volteo, para confirmar que la orientación se pierde por esa invariancia.
3. Otra semilla de cada encoder, para separar régimen de variabilidad entre entrenamientos.
4. Comparar con sondas no lineales y con los encoders supervisados en cada uno de los otros factores (configuraciones ya preparadas): ¿pasa el factor objetivo a las direcciones de mucha varianza y los demás a las escondidas?

## Cómo reproducirlo

```powershell
python scripts/walk_3dshapes.py --config configs/config_3dshapes_manifold_walk.yaml --model supervised_shape_n50000 --model supervised_shape_n50000_decoder_seed2 --model simclr_n50000
python scripts/prune_3dshapes.py --config configs/config_3dshapes_prune.yaml --model ...
python scripts/factors_3dshapes.py --config configs/config_3dshapes_prune.yaml --model ...
python scripts/collapse_3dshapes.py --config configs/config_3dshapes_manifold_walk.yaml --model ...
python scripts/compare_3dshapes.py --config configs/config_3dshapes_prune.yaml --model supervised_shape_n50000 --model supervised_shape_n50000_decoder_seed2 --model simclr_n50000
```
