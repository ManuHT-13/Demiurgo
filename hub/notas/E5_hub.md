# E5. Hub (Demiurgo)

**Fecha:** 2026-12-02 · **Tiempo:** 4-6 min por variante (los decoders del hub se entrenan una vez y se reutilizan)

## Qué se hizo

- **Modelos del hub:** `r18_forma`, `color_s0`, `escala_orient` y `r18_simclr` (forma, color, escala/orientación y un generalista no supervisado; dos arquitecturas). Candidatos para enchufar y medir redundancia: `forma_s0`, `forma_s1`, `color_s1` y `r18_aleatorio`.
- **Construcción:** PCA a k = 128 con las anclas, misma escala total por modelo, Procrustes generalizado (20 iteraciones, converge a un cambio relativo de 0,001) y matriz de acuerdo ρ = var(media) / media(var) por dirección (ρ = 1/N si los modelos son independientes, 1 si son idénticos). Compartido: ρ > 1/N + 0,5·(1 − 1/N). Privado de cada modelo: lo que queda fuera, comprimido al 95% de su varianza. Fusión = [compartido promediado | privados].
- **Tres variantes:** capa media (c3), capa media **blanqueando cada modelo antes del Procrustes generalizado** (la lección de E3) y capa final (emb).
- **Pruebas:** sondas de los 6 factores; compacidad (acierto frente a número de dimensiones); plug-in (una cabeza entrenada en coordenadas del hub se aplica a un modelo nuevo enchufado con una sola SVD, comparado con mapas directos por pares y con reentrenar); redundancia (R² del modelo nuevo explicado por el hub); nombrado de subespacios (span de las medias por clase); forja (sustituir el subespacio nombrado de x1 por el de x2, decodificar y juzgar con el juez compuesto, comparando con la imagen real de la rejilla con esos factores).
- **Baseline:** concatenación de las coordenadas PCA (en la variante blanqueada, de las coordenadas blanqueadas).
- Salidas: `resultados/e5_<variante>_*.csv` y `figuras/e5_<variante>_{espectro_acuerdo,forja}.png`.

## Resultados

### Compacidad (capa media, sin blanquear)

| | Dimensiones | Sonda media de 6 factores |
|---|---|---|
| Fusión | 79 | 0,992 |
| Concatenación | 512 | 0,999 |
| PCA de la concatenación a 64 | 64 | 0,991 |

La fusión es 6,5 veces más pequeña que la concatenación, pero **un PCA de la concatenación consigue lo mismo**, así que la ventaja en compacidad no es del hub. El subespacio compartido es pequeño (12 direcciones, ~3% de la varianza de cada modelo).

### Interoperabilidad (plug-in): el hub blanqueado gana, pero por poco

Acierto medio en los 6 factores de una cabeza entrenada antes, aplicada al modelo nuevo sin reentrenar:

| Modelo nuevo | Hub blanqueado (1 SVD) | Hub sin blanquear | Mejor mapa por pares | Sin alinear | Reentrenar (techo) |
|---|---|---|---|---|---|
| forma_s0 | **0,83** | 0,71 | 0,67 | 0,13 | 0,93 |
| forma_s1 | **0,82** | 0,64 | 0,65 | 0,13 | 0,92 |
| color_s1 | **0,71** | 0,61 | 0,65 | 0,11 | 0,75 |
| r18_aleatorio | **0,63** | 0,53 | 0,54 | 0,14 | 0,70 |
| r18_forma (deja-uno-fuera) | **0,82** | 0,59 | 0,59 | 0,14 | 0,88 |
| escala_orient (deja-uno-fuera) | **0,76** | 0,52 | 0,55 | 0,13 | 0,87 |

Con una sola SVD, el hub blanqueado recupera el **85-95% de lo que da reentrenar**.

**Corrección (revisión del 2026-12-03):** la columna "mejor mapa por pares" usa Procrustes **sin blanquear**, así que la comparación favorecía al hub. Con mapas por pares también blanqueados (misma cabeza propia de cada modelo del hub):

| Modelo nuevo | Hub blanqueado | Pares blanqueados (media / mejor) |
|---|---|---|
| forma_s0 | 0,83 | 0,77 / 0,78 |
| forma_s1 | 0,82 | 0,75 / 0,76 |
| color_s1 | 0,71 | 0,68 / 0,69 |
| r18_aleatorio | 0,63 | 0,60 / 0,61 |

La ventaja real del hub es de **2-6 puntos sobre el mejor par** (que en la práctica no se conoce de antemano) y de 3-6 sobre la media de pares. La mayor parte de la mejora frente a Procrustes viene del blanqueado, no del hub.

### Edición (forja): funciona al blanquear, pero no por la fusión

Media de los 6 factores (capa media); "cambio" = el juez ve el factor de x2, "resto" = los otros 5 siguen siendo los de x1:

| Variante | Representación | Cambio (nombrado / aleatorio) | Resto conservado | Los 6 correctos | MSE frente a la verdad |
|---|---|---|---|---|---|
| Sin blanquear | fusión | 0,37 / 0,07 | 0,81 | 0,14 | 0,033 |
| | concatenación | 0,37 / 0,04 | 0,88 | 0,18 | 0,027 |
| **Blanqueada** | fusión | 0,57 / 0,01 | 0,92 | 0,34 | 0,012 |
| | **concatenación** | **0,68 / 0,01** | **0,95** | **0,50** | **0,009** |

Por factor (blanqueada, concatenación): suelo 1,00, pared 0,97, tono del objeto 0,90, forma 0,52, orientación 0,52, escala 0,16. Sin cambiar nada, la reconstrucción tiene un MSE de 0,053 frente a la imagen objetivo; tras la forja, 0,009.

**Lectura:** el nombrado de subespacios en forma cerrada (medias por clase) sirve para editar colores casi perfectamente cuando el espacio está blanqueado. La ganancia viene del blanqueado, no de la fusión: la concatenación blanqueada edita mejor que el hub. La pureza de los subespacios nombrados sube de 0,26-0,46 a 0,58-0,80 al blanquear.

### Capa final

Sin dirección compartida (ρ por debajo del umbral en todas); la fusión pierde información (0,83 frente a 0,99 de la concatenación) y el plug-in falla (0,20-0,31). Es lo esperado: los especialistas colapsan en su factor y no hay nada común que alinear.

### Redundancia: no discrimina

El hub explica el 87-93% de la varianza de cualquier candidato, incluido el de etiquetas aleatorias. En la capa media todos los modelos codifican casi todo.

## Puerta

| Criterio | ¿Gana a la concatenación? |
|---|---|
| Compacidad | No (un PCA de la concatenación iguala) |
| Interoperabilidad | **Sí, por poco**: 0,63-0,83 con una SVD frente a 0,61-0,78 del mejor mapa por pares blanqueado |
| Edición | No; la edición funciona, pero en la concatenación blanqueada igual o mejor |

Se cumple en interoperabilidad, con una ventaja pequeña (2-6 puntos). El blanqueado aporta mucho más que el hub.

## Qué falló

- La lectura de las imágenes de verdad terreno del h5, imagen a imagen, se atascaba (el fichero está troceado en chunks que obligan a descomprimir cientos por imagen). Se cambió por lectura en bloques contiguos (~70 s).
- La primera figura de la forja desalineaba las filas (pares sin cambio en el factor descartados en unas filas y no en otras). Se corrigió; las métricas no cambian.
- En la variante blanqueada, la "fracción compartida" es igual para todos los modelos (0,297 = 38/128) porque todas las direcciones tienen la misma varianza; ahí no es informativa.
