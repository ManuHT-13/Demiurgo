# E7. Variante no emparejada

**Fecha:** 2026-12-03 · **Tiempo:** 24 min · **Resultado: negativo, con una explicación clara**

## Qué se hizo

- **Sin pares:** A usa las anclas 0-999 y B las 1.000-1.999, que son imágenes distintas. Ningún método sabe qué imagen corresponde a cuál.
- **Espacios:** PCA de cada modelo a k = 8, 32 y 128 componentes, sin blanquear (`pca`) o blanqueado (`blanqueado`), en c3 y c4.
- **Métodos** (implementados en torch, sin POT):
  - `gw_euclidea`, `gw_geodesica`: Gromov-Wasserstein entrópico (Peyré et al., 2016) sobre distancias euclídeas o geodésicas (grafo kNN + Dijkstra; se suben los vecinos hasta que el grafo es conexo). Mejor de 3 arranques; luego se ajusta Procrustes con el plan.
  - `+wp`: Wasserstein-Procrustes (Grave et al., 2019) iniciado desde GW.
  - `wp_aleatorio`: Wasserstein-Procrustes desde 3 rotaciones aleatorias.
  - Referencias: `emparejada` (Procrustes con las 1.000 parejas reales, la "solución correcta") y `aleatoria`.
- **Pares:** `forma_s0 → forma_s0` (el mismo modelo con imágenes distintas: control positivo), dos pares de la misma tarea con otra semilla y cuatro pares con tareas distintas o arquitecturas distintas.
- **Medidas:** retención con la sonda de B sobre las imágenes de evaluación (como en E3), acuerdo con la rotación emparejada (traza/k) y coincidencia de factores entre cada imagen de A y su vecina en B tras rotar.
- Salida: `resultados/e7_no_emparejada.csv`.

## Resultados

| Par | Emparejada | Mejor no emparejado | Comentario |
|---|---|---|---|
| `forma_s0 → forma_s0`, PCA (cualquier k) | 0,92-1,00 | 0,92-1,00 (GW+WP) | **Funciona**: recupera la rotación sin pares |
| `forma_s0 → forma_s0`, blanqueado | 0,91-1,00 | 0,92-1,00 con k = 8 y con k = 32 (geodésicas); 0,05-0,64 con k = 128 | El blanqueado lo estropea al subir k |
| `forma_s0 → forma_s1`, c3, k = 8 | 0,57-0,82 | 0,64-0,83 (GW euclídeo + WP) | Funciona solo con muy pocas dimensiones |
| `forma_s0 → forma_s1`, resto | 0,88-1,00 | ≤ 0,35; **−0,33** en c4 PCA | Empareja los 4 grupos de forma con la permutación equivocada |
| `color_s0 → color_s1` | 0,51-1,00 | ≤ 0,33 | Falla |
| `r18_forma → forma_s0`, c3, k = 8, blanqueado | 0,41 | 0,35 | Único acierto parcial entre arquitecturas |
| Resto con tareas o arquitecturas distintas | 0,0-0,98 | ≈ 0 | Falla |

- **Acuerdo con la rotación emparejada:** 0,3 como mucho (k = 8) y ≈ 0 con k ≥ 32. Wasserstein-Procrustes desde rotaciones aleatorias no encuentra nada en ningún caso (≈ 0).
- **Coincidencia de factores** con el vecino en B tras rotar: GW 0,11-0,16 por factor (azar 0,07-0,25), frente a 0,18-0,56 con la rotación emparejada.

## Por qué falla

1. **Simetría de 3D Shapes: el problema no es identificable.** Los factores son uniformes y los grupos (las 4 formas, los 10 tonos) tienen la misma forma y el mismo tamaño. Una red puede colocar la forma 1 donde otra coloca la forma 3, y con solo la geometría no hay manera de distinguir esa permutación de la correcta. El −0,33 exacto en `forma_s0 → forma_s1` es eso: acierto 0 en las 4 formas, (0 − 0,25)/(1 − 0,25) = −0,33. GW encuentra los grupos, pero los asigna permutados. En el mismo modelo la geometría coincide punto por punto y sí se resuelve.
2. **El blanqueado le quita a GW justo lo que usa.** En el espacio blanqueado todas las direcciones tienen la misma varianza. Con k grande, la nube es casi isótropa y sus distancias internas apenas tienen estructura que emparejar: incluso el mismo modelo falla con k = 128 blanqueado, y sin blanquear no. La blanqueada es el mejor mapa *con* pares, pero un mal punto de partida *sin* pares. La recomendación de la secuencia ("intentar la no emparejada sobre los espacios blanqueados") no se sostiene.
3. **Los grafos kNN están muy agrupados:** hicieron falta hasta 160-320 vecinos para que fueran conexos (en 24 de los 84 ajustes con geodésicas). Las geodésicas no aportan sobre la distancia euclídea.

## Conclusión

Capítulo corto y negativo, según el plan. Sin pares, la alineación solo funciona cuando las dos geometrías son casi idénticas (el mismo modelo), y no se puede resolver la simetría de un conjunto de datos con factores equiprobables. Haría falta alguna señal que rompa la simetría: unas pocas anclas emparejadas (semi-supervisado) o un conjunto de datos con distribuciones no uniformes. Lo primero sería lo natural si se retoma.
