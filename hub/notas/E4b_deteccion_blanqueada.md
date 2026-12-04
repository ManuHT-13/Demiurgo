# E4b. Detección de capas con puntuaciones blanqueadas

**Fecha:** 2026-12-03 · **Tiempo:** < 1 min · Sobre los 8 modelos y los 56 pares de ayer (`transferencia_por_capa_y_par.csv`)

## Qué se hizo

Tres puntuaciones sin etiquetas calculadas después de blanquear, con las anclas partidas en dos: se ajusta con la primera mitad y se mide con la segunda, para que no premien el sobreajuste de CCA con k grande.

- `retrieval_blanqueado`: retrieval top-1 entre 2.000 imágenes tras la rotación blanqueada.
- `correlacion_blanqueada`: correlación media por dimensión entre lo mapeado y B.
- `cca_top10`: media de las 10 primeras correlaciones canónicas, validadas en la otra mitad.

Se comparan con las de E4 (CKA, similitud de Procrustes y retrieval sin blanquear) frente al **acierto absoluto** del receptor, (acierto − azar)/(1 − azar). Salidas: `resultados/e4b_*.csv`.

## Resultados

| Puntuación | Spearman con la blanqueada | Elegir capas con ella (blanqueada) | Capas que elige |
|---|---|---|---|
| CKA | 0,21 | 0,39 | c1→c1 en 50 de 56 |
| Similitud de Procrustes | 0,24 | 0,39 | c1→c1 en 50 de 56 |
| Retrieval sin blanquear | 0,12 | 0,34 | c1→c1 |
| **Retrieval blanqueado** | **0,38** | **0,52** | c1→c1 15, c3→c3 11, c1→c2 11, c2→c2 10 |
| Correlación blanqueada | 0,17 | 0,31 | c1→c1 |
| CCA top-10 | 0,35 | 0,36 | c1→c1 |
| *Media al azar* | | *0,45* | |
| *Oráculo* | | *0,71* | c3-c4 |

- **El retrieval blanqueado es la mejor puntuación**, y la única que supera a elegir capas al azar (0,52 frente a 0,45). Cierra el 40% del hueco entre CKA (0,39) y el oráculo (0,71). CKA y las demás puntuaciones de ayer eligen peor que el azar.
- Las correlaciones canónicas, aun validadas, siguen premiando c1: en las primeras capas las redes se parecen más en todas las direcciones, y la transferencia útil está más adentro.
- **Puerta: mejora, pero no se cumple.** Detectar sin etiquetas dónde coser sigue siendo un problema abierto. El retrieval blanqueado sirve como filtro grueso, no para elegir la capa.
