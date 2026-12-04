# Revisión bibliográfica: qué hay ya y qué sería nuevo

**Fecha:** 2026-12-03 · Lectura dirigida a delimitar la novedad de la "rotación blanqueada" y de E7.

## La rotación blanqueada ya existe como métrica

- **Williams, Kunz, Kornblith y Linderman (2021), "Generalized Shape Metrics on Neural Representations"** ([arXiv:2110.14739](https://arxiv.org/abs/2110.14739)). Definen un blanqueado parcial con parámetro α (ec. 9): `X·(αI + (1−α)(XᵀCX)^(−1/2))`, seguido de una rotación ortogonal (ec. 10). Con α = 1 es Procrustes sobre datos centrados; con α = 0 es blanqueado ZCA más rotación, y los valores singulares son las correlaciones canónicas.
  - **Nuestra "blanqueada" es su caso α = 0**, salvo que la usamos como mapa entre modelos y no solo como distancia. Procrustes con escala global (Plato's Key) es el caso α = 1.
  - Proponen α como hiperparámetro y α > 0 para regularizar. En el texto leído no comparan qué α predice mejor la función.
- **SVCCA y PWCCA** (Raghu et al., 2017; Morcos et al., 2018): comparan representaciones con CCA, es decir, en el espacio blanqueado.
- **Maiorca et al. (2023), "Latent Space Translation via Semantic Alignment"** ([arXiv:2311.00664](https://arxiv.org/abs/2311.00664)): traducen espacios latentes con Procrustes tras **estandarizar cada coordenada** (media 0 y varianza 1 con las anclas, sec. 3.2). No decorrelan: es un paso intermedio entre nuestra Procrustes y nuestra blanqueada. Cosen encoders y decoders entre arquitecturas y modalidades. Defienden la estandarización frente a la normalización L2, pero no comparan quitándola.

## Que la similitud geométrica no predice la función también está descrito

- **Ding, Denain y Steinhardt (2021), "Grounding Representation Similarity with Statistical Testing"** ([arXiv:2108.01661](https://arxiv.org/abs/2108.01661)): **CKA no detecta cambios fuera de las ~10 primeras componentes principales**, aunque afecten a lo que se puede leer con sondas. Es el mismo fenómeno que nuestra E2 (sonda alta con CKA bajo). PWCCA es la más sensible y Procrustes queda en medio.
- **Csiszárik et al. (2021), "Similarity and Matching of Neural Network Representations"** ([arXiv:2110.14633](https://arxiv.org/abs/2110.14633)): con stitching afín, los índices de similitud (CKA, CCA) no indican el rendimiento de la red cosida. Es nuestra conclusión de E4.
- **Bansal et al. (2021), "Revisiting Model Stitching"** y **Lenc y Vedaldi (2015)**: el stitching como medida funcional.
- **Balogh y Jelasity (2024), "How not to Stitch Representations to Measure Similarity"** ([arXiv:2412.11299](https://arxiv.org/abs/2412.11299)): el stitching entrenado con la pérdida de la tarea puede producir representaciones fuera de distribución que funcionan. Nuestros mapas cerrados ajustados sin etiquetas de la tarea esquivan en parte esa crítica.

## Plato's Key y la hipótesis platónica

- **Plato's Key** (Hazy Research, Stanford, noviembre de 2026): rotación con escala global y forma cerrada entre LLMs, con un 41% de transferencia mediana y cadenas al 99%. Solo lo hemos leído en reseñas secundarias; hay que leer el original antes de citar cifras.
- **Huh et al. (2024), "The Platonic Representation Hypothesis"**: marco general.

## Variante no emparejada (E7)

- **Alvarez-Melis y Jaakkola (2018)**: alineación de embeddings de palabras con Gromov-Wasserstein.
- **Grave, Joulin y Berthet (2019)**: Wasserstein-Procrustes, que alterna transporte óptimo y Procrustes.
- **Jha et al. (2025), "Harnessing the Universal Geometry of Embeddings" (vec2vec)** ([arXiv:2505.12540](https://arxiv.org/abs/2505.12540)): traducen embeddings de texto sin pares con adversarios y consistencia cíclica.

## Qué queda como aportación propia

1. **No es nuevo el mapa** (α = 0 de Williams, o CCA). Lo que no hemos encontrado es la comparación **funcional** de α = 0 frente a α = 1 como mapa de traducción entre redes de visión: sondas del receptor, stitching real, decoder y edición. Tampoco la explicación con verdad terreno: la información de los factores que no son la tarea está en direcciones de poca varianza (E2), y Procrustes pondera por varianza.
2. **El banco controlado** (3D Shapes, factores conocidos, especialistas por factor, controles sin entrenar y aleatorios) con el que medir qué se transfiere y por qué.
3. **La corrección a Plato's Key en visión:** su rotación (α = 1) infravalora lo compartido entre tareas distintas (2% frente a 52% en c4).
4. Con cautela: **la elección de capas con una puntuación blanqueada** (E4b) y los **recorridos** (E6).

## Pendiente

- Leer el post original de Plato's Key y el apéndice de Williams et al. (por si comparan α con la decodificación).
- Comprobar si Maiorca et al. o sus continuaciones (relative representations, Moschella et al., 2023; Cannistraci et al., 2024) prueban el blanqueado completo.
- ~~Probar un blanqueado intermedio en E3~~: hecho (mapa `blanqueo_β`, σ^β con β = 0,25, 0,5 y 0,75). La transferencia sube de forma monótona con β; ver [2026-12-03-demiurgo-hub-ronda2.md](../../docs/2026-12-03-demiurgo-hub-ronda2.md).
- Probar la estandarización de Maiorca (por coordenada original, sin decorrelar) como mapa en E3.
