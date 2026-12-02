# Demiurgo: síntesis de ideas para el TFG

Documento resumen de todo lo discutido (2 de diciembre de 2026). Las valoraciones (viabilidad, novedad, riesgo) son mías y no están contrastadas con tu tutora ni con una revisión de literatura exhaustiva. Las referencias salen de búsquedas rápidas: léelas antes de afirmar nada en la memoria.

---

## 0. Resumen ejecutivo

- **Punto de partida:** el paper *Plato's Key* (Hazy Research, 25 nov 2026) muestra que una rotación más una escala global, ajustadas en cerrado, permiten que un LLM use las representaciones de otro. Tú quieres llevarlo a **modelos de visión, sin etiquetas**, con un algoritmo que detecte la transformación entre redes.
- **Dónde se ha llegado:** una herramienta llamada **Demiurgo** que toma modelos de visión congelados, los alinea en un **hub** (la "Forma"), separa lo compartido de lo privado, mide qué es intercambiable (atlas) y permite **forjar** representaciones mezclando subespacios de modelos distintos.
- **Idea recomendada:** núcleo = *Plato's Key controlado en 3D Shapes/CelebA con verdad terreno de los factores*; cierre = Demiurgo como herramienta de fusión; apuesta acotada = variante no emparejada.
- **Novedad (honesta):** moderada. Cada pieza tiene antecedentes. Lo más defendible es el **banco de pruebas con verdad terreno composicional**, el **atlas predictivo de intercambiabilidad** y el **nombrado causal de subespacios en forma cerrada**.
- **Marco filosófico:** la hipótesis platónica es la parte epistémica (¿convergen las redes hacia la Forma?). El Demiurgo del *Timeo* es la parte poiética (¿podemos construir a partir de ella?).

---

## 1. Plan original del TFG ("TFG Demiurgo")

1. Entrenar **tres encoders CNN**: supervisado, supervisado con etiquetas aleatorias y no supervisado.
2. Estudiar si una **MLP** entrenada con un objetivo generaliza sobre embeddings de una CNN con otro objetivo (todas las combinaciones).
3. Un **decoder por encoder** y medir su capacidad de reconstrucción.
4. Moverse por el **manifold** con cada decoder, midiendo la activación por canal y visualizando los mejores y peores canales con imágenes de máxima activación.
5. **Podar** los canales de menor activación y estudiar el rendimiento.
6. Opcional: repetir con varios datasets (CIFAR-10, uno de imágenes grandes, uno de caras), medir la suavidad del manifold y la capacidad de suavizarlo manteniendo la generalización.
7. Idea explorada: **difusión** en lugar de decoder.
8. Todo bajo la **hipótesis platónica**. Dataset principal: **CelebA**, con **3D Shapes** como piloto.

---

## 2. Plato's Key: qué hace el paper

*Plato's Key* (Cheng, Liu, Yau, Ré; Hazy Research, 25 nov 2026).

**Idea.** El recuerdo factual en un LLM se parece a una búsqueda clave-valor. Las capas tempranas y medias construyen una **clave** en el último token del sujeto ("France"), y las capas posteriores recuperan el **valor** ("Paris"). El experimento sustituye la clave del receptor ("Germany") por la del donante ("France") **rotada y escalada**, y mira si el receptor responde "Paris".

**El mapa.** Con medias `μ_A`, `μ_B` y matrices centradas `Z̃_A`, `Z̃_B` (una clave por columna):

```
ẑ_B = μ_B + s · R · (z_A − μ_A)
R = U Vᵀ,   donde  Z̃_B Z̃_Aᵀ = U Σ Vᵀ   (Procrustes ortogonal, SVD)
s = proporción de normas de Frobenius para igualar la dispersión del receptor
```

Se ajusta en cerrado con menos de 5.000 hechos que ambos modelos recuerdan. "Rotación" incluye reflexiones y mapas semiortogonales entre dimensiones distintas.

**Resultados principales (12 LLMs, 8 familias, 1,5B a 27B, 20 pares, 8.800 hechos):**

| Resultado | Cifra |
|---|---|
| Transferencia de la rotación (mediana) | 41% |
| Referencia: self-swap (mediana) | 55% |
| Retención respecto al self-swap | 73% (60 a 93%) |
| Controles (rotación aleatoria, barajada) | como mucho 2,2% |
| Cadena A→B→C frente a A→C | 99% (40 de 47 cadenas ≥95%) |
| Rotación en 256 componentes principales | 74% de la rotación completa |
| "Dark memories" recuperadas | 18% (56% de los fallos lo eran) |
| Wasserstein Procrustes (sin parejas) | 87% de la rotación emparejada |
| Selección de capas por mKNN | 4,5% (frente a 41% por transferencia) |

**Mensajes clave.**
- Similitud geométrica no implica intercambiabilidad funcional: mKNN pica en el primer 5% de profundidad, la transferencia pica al 22 a 38%.
- Otros mapas (ridge, MLP, rotación blanqueada) rara vez mejoran la rotación.
- Hay indicios de una estructura compartida de bajo rango entre LLMs.

---

## 3. Traducción a visión

| Plato's Key (LLM) | Versión en visión |
|---|---|
| Hecho = (sujeto, relación) → respuesta | Imagen x → su salida final (clase, embedding, atributos) |
| Clave = estado del último token del sujeto en la capa ℓ | Estado interno de la imagen en la capa ℓ: token CLS, o parches del objeto |
| Swap de la clave por la del donante rotada | Sustituir la clave de x₂ en el receptor por la de x₁ del donante, rotada y escalada |
| Acierto: el receptor responde lo del donante | El receptor produce la salida de x₁ |
| Ajuste con <5.000 hechos que ambos recuerdan | Pares (misma imagen por ambas redes) donde ambas son coherentes |

**Detalle crítico: el swap debe ser parcial.** En el paper cambia un solo estado y el resto del contexto sigue llevando información del sujeto original, por eso el self-swap es 55% y no 100%. En visión, sustituir todo el mapa de activaciones hace trivial el self-swap. Por tanto:
- **ViT:** sustituir solo el token CLS en la capa ℓ, o solo los parches del objeto.
- **CNN:** sustituir la región espacial del objeto en el mapa de activaciones.

**Todo se puede hacer sin etiquetas:**
- Mapa: Procrustes cerrado con una escala global, ajustado con la misma imagen por ambas redes.
- Métrica: tras el swap, ¿la salida del receptor es la más cercana (top-1) a la salida del donante para x₁ en una galería de embeddings del propio receptor? Es un análogo de la transfer accuracy sin etiquetas.
- Selección de capas: barrido (ℓA, ℓB) y elegir por la métrica de swap, no por CKA ni mKNN.

**Obstáculos específicos de visión:** rejillas de parches distintas (14 frente a 16), anchuras distintas (PCA o mapas semiortogonales), y que en capas tempranas una rotación no puede corregir diferencias espaciales.

**Primer experimento propuesto:** DINOv2-S y DINOv2-B (misma familia) y MAE o CLIP-visión (otra familia), ~5.000 imágenes, swap de CLS, barrido de capas y métrica de retrieval.

---

## 4. Variante no emparejada

**Emparejada.** La misma imagen pasa por ambos modelos y sabes qué punto de A corresponde a cuál de B. Procrustes se resuelve directo.

**No emparejada.** Solo tienes dos nubes de puntos, sin la lista de parejas. Hay que averiguar a la vez la correspondencia y la rotación:

1. Rotación inicial aproximada.
2. Con ella, correspondencia más probable (transporte óptimo, Sinkhorn).
3. Con esa correspondencia, recalcular la rotación con Procrustes.
4. Repetir hasta estabilizar. Es **Wasserstein-Procrustes**.

**Gromov-Wasserstein** es una alternativa: compara las **distancias** dentro de cada nube y no necesita coordenadas comunes para empezar.

**Tu variante propuesta:** enriquecer los puntos de cada encoder con puntos intermedios por **kNN + Dijkstra** (geodésicas) y aplicar Wasserstein Procrustes entre los manifolds.

**Observaciones:**
- En 3D Shapes tienes 480.000 imágenes reales (rejilla completa), así que no necesitas inventar puntos para densificar. Las geodésicas son más útiles como **matriz de distancias** para Gromov-Wasserstein.
- Un grafo kNN sobre embeddings colapsados (supervisados) queda **desconectado** (una componente por clase) y Dijkstra devuelve infinito. Revisa la conectividad según `k`.
- Un `k` grande crea atajos que rompen la geodésica.
- En Demiurgo no hace falta (tienes las parejas gratis). Sirve para preguntar: ¿habría encontrado la correspondencia sin pistas? Con la solución emparejada como respuesta correcta para comprobarlo.

---

## 5. Experimento mínimo (forma frente a color)

Dos modelos en 3D Shapes (uno detecta forma, otro color), Procrustes ortogonal, tomar un embedding, transformarlo y decodificar con el decoder de B.

**Lo que cabe esperar con forma frente a color:** un encoder de formas descarta el color y uno de colores descarta la forma. Como los factores son independientes, el mapa no puede inventar lo que A no contiene. El resultado será probablemente borroso o fuera de distribución. Es un negativo *esperado*, no una prueba de que el método falle.

**Controles que lo hacen informativo:**
1. Dos modelos del **mismo factor con semillas distintas** (si ahí falla, el error está en tu implementación).
2. **Capa media** en lugar de la final.
3. Un modelo **generalista** (autoencoder).
4. Rotación aleatoria y pares barajados.

**Cómo hacerlo con verdad terreno.** Usa embeddings de imágenes reales pasadas por ambos modelos y compara:
- `decoder_B(map(z_A(x)))` (traducido),
- `decoder_B(z_B(x))` (techo),
- `x` (original).

**Cómo medirlo:** MSE y SSIM frente al techo; clasificadores por factor entrenados en imágenes reales y aplicados a las reconstrucciones; distancia al vecino más cercano en el conjunto de embeddings de B (fiabilidad del decoder); ciclo A→B→A.

---

## 6. Problema de identificabilidad

3D Shapes es una rejilla completa de factores independientes. Según recuerdo: color del suelo, color de la pared y color del objeto (10 valores cada uno), escala (8), forma (4) y orientación (15), unas 480.000 imágenes.

Un encoder supervisado colapsa su capa final en clusters (4 si detecta forma, 10 si detecta color). Como los factores son independientes, cada cluster de forma contiene todos los colores por igual. Entonces la correspondencia entre ambos espacios **no es semánticamente identificable**: Wasserstein Procrustes devolverá *una* transformación sin significado.

**Consecuencia:** es un caso de **divergencia controlada**. Las capas finales no deberían alinearse y las capas medias quizá sí. El resultado que vale una memoria es **dónde se pierde la alineación al avanzar en profundidad**.

Una referencia externa útil: medir `CKA(capa ℓ de cada encoder, target ideal)` por capa y régimen de entrenamiento, con targets ideales por factor (círculo para tonos, línea para ordenados, one-hot para forma). No necesita emparejar los encoders entre sí.

---

## 7. Demiurgo: la herramienta

### 7.1 Concepto

Una herramienta que, dado un conjunto de modelos de visión congelados, **descubre qué comparten y qué es privado de cada uno**, mide qué es intercambiable y permite **forjar** representaciones nuevas componiendo subespacios de modelos distintos.

### 7.2 Módulos

| Módulo | Qué hace |
|---|---|
| **Sombras** | Registra modelos y capas, extrae embeddings con anclas (las mismas imágenes por todos) |
| **Forma** | Construye el hub con Procrustes generalizado y CCA: subespacio compartido más privados por modelo |
| **Atlas** | Por modelo y capa: qué factores contiene y en qué subespacio. Por par: cuánto es intercambiable (swap, estabilidad entre mitades, consistencia de cadena) |
| **Forja** | `forjar(imagen_A, tomando={color: imagen_B, forma: imagen_C})`: compone en el hub, proyecta a cualquier modelo y decodifica |

Un modelo nuevo entra con una sola SVD contra las anclas, y el atlas indica qué aporta de nuevo y qué es redundante.

### 7.3 Qué es un hub

Cada red aprende su propio sistema de coordenadas. Dos modelos pueden codificar lo mismo con vectores que no se parecen en nada, como dos mapas del mismo país girados. Un hub es un **sistema de coordenadas común** más **una transformación por modelo** hacia él (hub y radios). Son N mapas en lugar de N·(N−1). No se tocan los pesos ni se reentrena nada: es una capa de traducción.

```
 Modelo A (forma)   ──R₁──►┐
                           │   ┌───────────────────────┐        ┌─ Sondas (factores por capa)
 Modelo B (color)   ──R₂──►┼──►│ HUB: la Forma         │───────►┼─ Decoder único
                           │   │  compartido (lo Mismo)│        └─ Forja (mezcla subespacios)
 Modelo C (esc./or.) ─R₃──►┘   │  privado A | B | C    │
                               └───────────────────────┘
```

### 7.4 Construcción paso a paso

1. **Anclas.** Unas miles de imágenes que pasan por todos los modelos. Para cada modelo `i`, la matriz `Z_i` (imágenes × dimensiones) en la capa elegida.
2. **Igualar dimensiones.** Centrar y PCA a un `k` común (por ejemplo 64 a 256).
3. **Procrustes generalizado.** Consenso inicial `G` (media o un modelo de referencia). Para cada modelo, la rotación `R_i` que mejor lleva `Z_i` a `G` (SVD cerrada). Actualizar `G` como la media de los `Z_i R_i` y repetir pocas iteraciones.
4. **Separar compartido y privado.** CCA generalizada (o descomposición de la matriz de acuerdo entre modelos) sobre los embeddings rotados. Direcciones de alta coincidencia = compartido (lo Mismo). Direcciones donde solo varía un modelo = privado (lo Otro).
5. **Fusionar.** `[compartido promediado | privado A | privado B | privado C]`. Promediar lo compartido reduce ruido; sumar lo privado aporta lo complementario.
6. **Orientar el hub.** El hub queda definido salvo una rotación global. En 3D Shapes se orienta hacia las coordenadas ideales de los factores para que cada dirección tenga significado.

### 7.5 Ejemplo con 3D Shapes

Modelos: A (forma), B (color), C (escala y orientación), más un generalista no supervisado y el de etiquetas aleatorias como control. Esperable: cada modelo aporta sobre todo un bloque privado y lo compartido es pequeño (lo dirá la CCA, no se asume). Una sonda de los 6 factores sobre el espacio fusionado debería acertarlos todos. Un modelo D que también detecte forma caerá casi todo en el compartido con A y el atlas lo marcará como redundante.

### 7.6 Qué no es

- **No inventa información:** si ningún modelo codifica el color, el hub no puede recuperarlo.
- **No es model merging:** no mezcla pesos ni crea un modelo nuevo.
- **Asume que la diferencia es sobre todo una rotación.** No hay garantía en cualquier par de capas, y las capas finales colapsadas suelen ser peores que las medias.

### 7.7 Qué debe batir (el baseline crítico)

Concatenar los embeddings ya junta la información sin alinear nada. Demiurgo tiene que ganar en algo que la concatenación no da:

1. **Compacidad:** el espacio fusionado no duplica la información compartida.
2. **Interoperabilidad:** una cabeza o decoder entrenado una vez sigue sirviendo si enchufas un modelo nuevo o cambias uno, sin reentrenar. Es el argumento más fuerte.
3. **Edición composicional:** coger el subespacio de color de x₂ y el resto de x₁, y que el decoder genere x₁ con el color de x₂.

Otros baselines: mapas directos por pares, y si hay tiempo una rotación entrenada tipo MAS.

---

## 8. Manifold walk (recorridos del manifold)

El recorrido es el **instrumento de medida** de todo el sistema: comprueba continuidad, no solo puntos aislados.

| Módulo | Uso del recorrido | Qué mides |
|---|---|---|
| Atlas | Variar un solo factor y ver qué subespacio y canales responden | Qué dirección es "color" o "forma", cuántos canales dependen de cada factor |
| Forma | Distancias geodésicas con kNN + Dijkstra | Suavidad, conectividad, dimensión efectiva por modelo y capa |
| Mapa | Aplicar el mapa a puntos intermedios, no solo a los de ajuste | Si generaliza fuera de las anclas |
| Forja | Interpolar entre dos imágenes en el hub y decodificar | Si al cambiar un factor solo cambia ese, de forma continua y monótona |

**Ventaja de 3D Shapes: recorridos reales con verdad terreno.** Toma imágenes que varían un solo factor paso a paso (por ejemplo, el tono del objeto en sus 10 valores) y compara la trayectoria de sus embeddings en A, la misma trayectoria tras el mapa a B y lo que decodifica B. Mide monotonía, suavidad (longitud y curvatura) y si el resto de factores permanece constante.

**Otras piezas del plan original que encajan:**
- Canales de mayor y menor activación e imágenes de máxima activación: figura cualitativa del atlas.
- **Poda guiada por el atlas:** poda los canales marcados como privados y comprueba si se conserva la transferencia de lo compartido; poda los compartidos y comprueba si cae. Es una intervención causal más.
- Distancia de un punto forjado al manifold del receptor como indicador de fiabilidad del decoder.

**Cuidados:** grafo kNN desconectado en encoders colapsados; las geodésicas kNN son interpolaciones a trozos que pueden salirse del manifold; un decoder solo es fiable en la región donde se entrenó.

---

## 9. Marco filosófico: el Demiurgo del *Timeo*

La caverna es de *La República*. El *Timeo* aporta el verbo que falta: **construir** ordenando materia preexistente según un modelo. Cita los pasajes tras contrastarlos con una traducción.

| *Timeo* | En tu proyecto |
|---|---|
| Paradigma: el modelo eterno al que mira el Demiurgo | La estructura real de los factores (hub), con verdad terreno en 3D Shapes |
| Eikón: el cosmos es una imagen del modelo | La representación de cada modelo, un reflejo parcial; la métrica de fidelidad mide cuánto se parece |
| Materia preexistente: no crea de la nada | Los modelos congelados: no entrenas nada, ordenas lo que contienen |
| Necesidad (Ananke): el Demiurgo la persuade pero no la vence | Límites de información: ninguna rotación recupera lo que el donante descartó |
| Alma del mundo: mezcla de Ser, lo Mismo y lo Otro en proporciones armónicas | Subespacio compartido y privados del hub, compuestos en un espacio unificado |
| Geometría de los elementos: la materia se construye con sólidos regulares | Representación como geometría: manifolds, rotaciones, Procrustes |
| Relato verosímil (*eikós mythos*) | Afirmaciones empíricas y graduales, con intervalos y controles |
| El Demiurgo es bueno y busca el máximo parecido al modelo | Objetivo de la forja: máxima fidelidad a la Forma |
| El tiempo como imagen móvil de la eternidad | El recorrido del manifold como movimiento sobre una estructura fija (guiño) |

**Uso en la memoria:** una sección de introducción, nombres de módulos (Sombras, Forma, Atlas, Forja) y una lectura de Ananke en la discusión para los resultados negativos. Aclara que usas el Demiurgo benévolo del *Timeo*, no el gnóstico. No lo sobrecargues en un TFG técnico.

---

## 10. Trabajo relacionado y novedad

**Lo que ya existe** (identificadores de arXiv extraídos de búsquedas rápidas; verifícalos):

| Tema | Trabajo | Qué hace |
|---|---|---|
| Alineación en visión | Auditoría de convergent learning (2502.18710) | Procrustes ortogonal alinea casi tan bien como regresión lineal en docenas de modelos de visión |
| Traducción latente | Latent Space Translation via Semantic Alignment (2311.00664) | Transformación entre espacios con anclas, stitching sin entrenamiento adicional |
| Traducción no supervisada | vec2vec (2505.12540) | Adversario más consistencia de ciclo, sobre todo texto |
| Mapas funcionales | Latent Functional Maps (2406.14183) | Correspondencias no supervisadas y transferencia entre espacios |
| Alineación no supervisada | Hyperspherical Geodesic Matching (2608.28840) | Transformaciones ortogonales, evaluado en stitching |
| Alineación baricéntrica | Universal embedding space (2602.09225) | Modelos diversos alineados en un espacio universal |
| GCCA multi-encoder | MOSAIC (2610.33059) | Proyecciones por encoder y latente común (patología) |
| Consenso y privado | Displacement Geometry (2609.24209) | Subespacio de consenso y de bajo consenso tras Procrustes |
| Compartido/privado | Teachers as Modalities (NeurIPS 2026) | Factorización compartida y privada para destilación multi-profesor |
| Conocimiento complementario | KPU (2508.14707) | Unifica profesores en un espacio latente compartido |
| Enchufar sin reentrenar | TaCA (2306.12642) | Adaptadores para sustituir un modelo base sin adaptar lo de encima |
| Intercambio causal | Model Alignment Search (2501.06164) | Rotaciones que aíslan un subespacio intercambiable entre redes (con gradiente) |
| Stitching funcional | Model Stitching (2303.11277) | Mide hasta qué punto dos representaciones son intercambiables |
| Interpretabilidad en visión | Prisma (2504.19475) | Toolkit sobre un modelo cada vez |

**Valoración de novedad (mía):**

| Nivel | Valoración |
|---|---|
| Idea nueva a nivel de método | Baja: recombinación de piezas conocidas |
| Novedad como herramienta integrada | Media, sujeta a búsquedas más exhaustivas |
| Novedad en la evaluación (verdad terreno, controles, atlas predictivo) | Media-alta; lo más defendible |
| Para un TFG | Más que suficiente |

**Dónde puede haber algo propio:**
1. Atlas de intercambiabilidad **calibrado con verdad terreno**, que predice la transferencia real.
2. **Nombrado causal de subespacios en forma cerrada** (MAS lo aprende con gradiente).
3. **Forja multi-modelo** sobre un hub compartido, decodificando por cualquier modelo.
4. El **benchmark** con especialistas complementarios, controles y recorridos reales.

**Cómo presentarlo:** no como "método nuevo" sino como *estudio controlado y herramienta*: "¿qué se puede fusionar entre especialistas visuales, con qué mapa cerrado y cómo se mide?".

---

## 11. Todas las ideas, con valoración

Puntuaciones de 1 a 5, juicio mío.

| # | Idea | Factible | Razonable | Innovadora | Interesante |
|---|---|---|---|---|---|
| A | Plan original (3 encoders, MLPs cruzadas, decoders, recorrido, poda, multi-dataset, difusión) | 3 | 2 | 2 | 3 |
| B | Plato's Key en visión con zoo preentrenado | 5 | 4 | 2 | 4 |
| C | **Plato's Key controlado en 3D Shapes/CelebA** (swap por factor, CKA con target ideal, controles) | 4 | 5 | 4 | 5 |
| D | Variante no emparejada (GW sobre geodésicas, Sinkhorn-Procrustes) | 2 | 3 | 4 | 4 |
| E | Demiurgo como herramienta de fusión (hub, compartido más privado, plug-in, forja) | 3 | 4 | 3 | 4 |
| F | Priors de manifold con CKA al entrenar | 2 | 2 | 3 | 3 |
| G | Experimento mínimo forma frente a color con decoder | 5 | 5 | 1 | 3 |
| H | Análogo de dark memories | 3 | 3 | 3 | 4 |

**Combinación recomendada:** núcleo = C, con G como primera prueba de humo; cierre = E (Demiurgo); apuesta acotada = D; la réplica a escala (B) como contraste si sobra tiempo. Dejar fuera o como opcional: F, difusión y poda aislada.

**Sobre F:** el paper *Manifold Pretraining Engineering* (nov 2026, lenguaje y aritmética) usa una pérdida `1 − CKA` para acercar las representaciones de un concepto a un manifold objetivo, con control de objetivo barajado y ventanas de entrenamiento (5% a 40%). Es inspiración para targets ideales y controles, pero trasladarlo a visión es una hipótesis tuya y no un resultado. Dato útil: imitar la geometría de un modelo maduro no mejoró claramente el aprendizaje, a diferencia de una geometría regular y ajustada a la computación.

---

## 12. Utilidad

**Científica:**
- Probar la hipótesis platónica de forma **funcional** (¿una red puede *usar* la representación de otra?) y no solo por similitud.
- Diagnosticar a qué profundidad comparten estructura dos redes y dónde divergen.
- Interpretabilidad: una rotación basta para leer la clave de otra red, lo que sugiere estructura común de bajo rango.

**Práctica:**
- Cambiar de modelo sin reentrenar lo de encima (cabezas, decoders, índices de búsqueda).
- Comunicación entre modelos con representaciones compactas.
- Reutilizar conocimiento sin destilar (germen de Demiurgo).

**Límites:** el mapa retiene en torno al 73% del self-swap, no el 100%; necesita anclas emparejadas (o resolver el caso no emparejado, más frágil); para uso práctico ya existen adaptadores entrenados que suelen rendir más. La ventaja del enfoque cerrado es el coste y la interpretabilidad.

---

## 13. Coste del Procrustes

Es el paso más barato del pipeline: se resuelve en cerrado (covarianza cruzada `O(n·d_A·d_B)` y SVD del orden de `O(min(d)²·max(d))`). Con 128 a 2.048 dimensiones y unos miles de imágenes tarda de milisegundos a segundos en CPU. Con las 480.000 imágenes de 3D Shapes acumulas la covarianza por lotes y solo guardas una matriz `d × d`.

El coste real está en: entrenar modelos y decoders, extraer embeddings (una vez, y se guardan), el barrido de capas (100 pares de capas si hay 10 por modelo) y las variantes no emparejadas (Sinkhorn, GW), que iteran con matrices `n × n`.

Como el mapa es casi gratis, puedes validarlo bien: varias semillas, controles, y ajuste en distintos subconjuntos para comprobar la **estabilidad de R** entre mitades.

---

## 14. Hoja de ruta por fases

Los tiempos son estimaciones. Con las prácticas empezando en febrero de 2027, el objetivo razonable es completar **hasta la fase 4 antes de entonces**.

| Fase | Qué se hace | Entregable | Puerta de decisión |
|---|---|---|---|
| 0. Acuerdo (1 sem.) | Leer los 3 trabajos más cercanos; hablar con la tutora y con tu compañera | Pregunta central y reparto de capítulos | ¿Aprueba la tutora el enfoque? |
| 1. Base en 3D Shapes (1–2 sem.) | Especialistas por factor, un generalista no supervisado, el de etiquetas aleatorias y dos semillas de control; decoders por modelo | Modelos y embeddings por capa guardados | Cada especialista acierta su factor |
| 2. Qué contiene cada capa (1 sem.) | Sondas lineales de los 6 factores por capa y modelo; CKA de cada capa con targets ideales | Figura 1: contenido por capa y CKA con el ideal | Capas finales específicas, medias más generales |
| 3. Alineación emparejada (1–2 sem.) | Procrustes por capa, CCA compartido/privado, transferencia por factor, swap con decoder | Figura 2: transferencia por capa y par, con controles | ¿Hay estructura compartida más allá del azar? |
| 4. Cadenas y detección de capas (1 sem.) | A→B→C frente a A→C; puntuar pares de capas sin etiquetas (ciclo, estabilidad entre mitades) | Tabla de consistencia | ¿Predice la puntuación la transferencia real? |
| 5. Demiurgo (2–3 sem.) | Procrustes generalizado con consenso, fusión, baseline de concatenación, plug-in test, edición por subespacios | Librería mínima con API y figura de fusión | ¿Gana a la concatenación en compacidad, interoperabilidad o edición? |
| 6. No emparejada (acotada, 2 sem.) | GW sobre geodésicas más Procrustes, evaluada contra el emparejado | Capítulo corto, positivo o negativo | Cortar si no converge |
| 7. CelebA (2–3 sem.) | Especialistas por grupo de atributos; repetir 2, 3 y 5 con N≥4 | Escalado de resultados | Solo si 1–5 salieron bien |
| 8. Memoria | Escribir en paralelo desde la fase 3 | Memoria | |

**Reglas prácticas:**
- Guardar embeddings por capa desde la fase 1.
- Las fases 2 y 3 son el núcleo: con buenos controles ya hay TFG defendible.
- La fase 6 es una apuesta acotada que no debe bloquear la 5.
- Scripts con argumentos por línea de comandos y semillas fijas.
- Cada figura con su control al lado desde el principio.

---

## 15. Evaluación y controles

**Métricas:**
- Transferencia: retrieval top-1 tras el swap (sin etiquetas) y acierto por factor con sondas.
- Retención respecto al self-swap.
- Cadena A→B→C frente a A→C; rotación en 256 componentes frente a la completa.
- Reconstrucción (MSE, SSIM) frente al techo `decoder_B(z_B(x))`.
- Clasificadores por factor sobre las reconstrucciones.
- Monotonía, suavidad y factores constantes en recorridos reales.
- Estabilidad de `R` entre mitades del dataset (ángulos principales).
- Distancia al manifold del receptor como indicador de fiabilidad.

**Controles:**
- Self-swap (referencia), rotación aleatoria, pares barajados.
- Dos semillas del mismo factor.
- Encoder de etiquetas aleatorias (no debería aportar nada a la fusión).
- Otros mapas: ridge, ridge reescalado, MLP, rotación blanqueada.
- Concatenación y mapas directos por pares como baseline de Demiurgo.

**Pruebas específicas de Demiurgo:**
- El atlas **predice** la transferencia medida (correlación entre su puntuación y el swap real).
- Un subespacio nombrado como "color" cambia el color y deja intactos los demás factores en la salida del decoder.
- Una imagen forjada tomando factores de tres imágenes se parece a la construida con los factores reales.
- Un modelo nuevo se integra con una SVD y rinde cerca de reentrenar todo.

---

## 16. Riesgos y plan B

| Riesgo | Mitigación / plan B |
|---|---|
| Capas finales colapsadas: factores independientes sin correspondencia | Trabajar en capas medias; el atlas dice dónde acaba la estructura compartida; es un resultado válido |
| La fusión no supera a la concatenación | Quedarse con v0 (atlas) y v1 (hub y nombrado), que ya son TFG sólido |
| El nombrado de subespacios queda entremezclado | El atlas sigue siendo un diagnóstico útil sin la forja |
| La variante no emparejada no converge | Capítulo corto de análisis de identificabilidad con la emparejada como referencia |
| Solapamiento con trabajo existente | Leer MAS, consenso/privado y GCCA multi-encoder; consultar a la tutora; posicionar como estudio y herramienta |
| Anchuras y rejillas de parches distintas | PCA a `k` común, mapas semiortogonales, remuestreo a una rejilla común |
| Tiempo (prácticas desde febrero) | Fases 0–4 antes de febrero; la fase 7 es lo primero que se cae |

**Versiones entregables de la herramienta:**
- v0: Atlas (el núcleo de Plato's Key).
- v1: Hub con nombrado de subespacios.
- v2: Forja.
- v3: CelebA con especialistas por grupo de atributos.

---

## 17. Decisiones pendientes

1. **Hablar con la tutora (Mailyn)** para validar el enfoque y la delimitación de novedad antes de reestructurar.
2. **Acordar con tu compañera** el reparto de capítulos (TFG conjunto, una sola memoria): por ejemplo, una persona encoders, decoders y pipeline, y la otra alineación y evaluación; o la parte de manifold y poda como capítulo suyo y la rotación como hilo conjunto.
3. **Decidir** entre empezar por el zoo preentrenado (réplica rápida) o por tus encoders controlados en 3D Shapes.
4. **Confirmar** el alcance: qué sale del plan original (difusión, poda aislada, multi-dataset) y qué se queda.

**Primer paso concreto:** esqueleto del pipeline (carga de 3D Shapes, entrenamiento de especialistas, extracción y guardado de embeddings por capa), Procrustes con escala y la tabla de swaps con retrieval.

---

## 18. Glosario

- **Embedding / representación:** vector que una capa asigna a una imagen.
- **Ancla:** imagen que pasa por todos los modelos, para ajustar los mapas.
- **Procrustes ortogonal:** la rotación (u reflexión) que mejor lleva una nube de puntos a otra; se resuelve con una SVD.
- **Procrustes generalizado:** lo mismo para N nubes a la vez, alineándolas a un consenso.
- **CCA / GCCA:** análisis de correlación canónica (generalizado a varios modelos); encuentra las direcciones donde los modelos coinciden.
- **CKA:** medida de similitud entre representaciones, invariante a rotación y escala.
- **Swap:** sustituir un estado interno del receptor por el del donante transformado y observar la salida.
- **Self-swap:** swap con el estado de otra entrada del propio receptor; referencia de lo que se puede esperar.
- **Hub:** sistema de coordenadas común al que se mapea cada modelo.
- **Compartido / privado:** lo que varios modelos codifican en común frente a lo que codifica solo uno.
- **Atlas:** mapa de qué contiene cada modelo y capa, y cuán intercambiables son.
- **Forja:** composición de subespacios de distintos modelos para generar una representación nueva.
- **Wasserstein-Procrustes / Gromov-Wasserstein:** alineación sin parejas, iterando correspondencia y rotación, o comparando distancias internas.
- **Geodésica:** distancia a lo largo del manifold, aproximada con un grafo kNN y Dijkstra.
- **Dark memory:** conocimiento que el modelo almacena pero no recupera.
- **Paradigma, eikón, Ananke:** modelo eterno, imagen o copia, y necesidad que limita al Demiurgo en el *Timeo*.
