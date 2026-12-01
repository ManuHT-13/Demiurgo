# Estado actual del proyecto

**Fecha:** 2026-12-01, 18:30

Resumen de dónde está el análisis de representaciones en 3D Shapes: qué modelos hay, qué está comprobado, qué se ha corregido en el método y qué falta. Los conceptos están en [Manifold walk y poda del espacio latente](2026-12-01-manifold-walk-y-poda.md); la comparación entre regímenes, en [¿Convergen las representaciones?](2026-12-01-respuesta-hipotesis-platonica.md); y las líneas abiertas, en [Resultados interesantes y por dónde tirar](2026-12-01-resultados-interesantes-y-lineas.md).

## En pocas líneas

- **Dos regímenes analizados:** encoder ResNet-18 supervisado en `shape` y encoder SimCLR, los dos con las mismas 50.000 imágenes, cada uno con su decoder sobre `avgpool` (512 dimensiones). Hay además un segundo decoder del supervisado como control.
- **Respuesta provisional a la hipótesis platónica:** los dos modelos representan casi todos los factores del mundo y se parecen a él por igual, pero entre sí se parecen poco y organizan el espacio de forma opuesta.
- **Hallazgo principal:** el supervisado esconde la información que no es la forma en direcciones de poca varianza; SimCLR la deja a la vista. Las medidas de convergencia habituales (vecinos, CKA) no ven la información escondida.
- **El manifold walk:** el original se quedaba parado y no aportaba nada que no diera el jacobiano en los datos reales. El corregido avanza y, en el supervisado, recorre escenas reconocibles cerca de los datos; en SimCLR se aleja de los datos sin cambiar la imagen.
- **Falta:** el tercer régimen (etiquetas aleatorias), otras semillas de los encoders y los ajustes pendientes de poda y métricas.

## Modelos

Todos usan el mismo split (`3dshapes_shape_split_seed42.npz`, semilla 42) y la misma muestra de 50.000 imágenes de train (`3dshapes_shape_train_subset_seed43_n50000.npz`). Los decoders se entrenan con esas mismas imágenes, 10 épocas.

| Modelo | Estado | Datos clave |
|---|---|---|
| Encoder supervisado (`shape`) | Entrenado | Validación 100 %, test 99,999 %. Mejor época: 2 |
| Decoder del supervisado, semilla 42 | Entrenado | MSE de validación 0,063 |
| Decoder del supervisado, semilla 43 | Entrenado | MSE 0,063 |
| Encoder SimCLR | Entrenado (100 épocas) | Acierto contrastivo en validación 81 %; la pérdida aún bajaba al final |
| Decoder de SimCLR | Entrenado | MSE 0,056 |
| Encoder con etiquetas aleatorias (50.000) | Sin entrenar | 2,5-4 h; no se sabe si memorizará |
| Encoders supervisados en otros factores | Sin entrenar | Configuraciones preparadas (`config_3dshapes_supervised_*_n50000.yaml`) |

Como referencia, predecir la imagen media da un MSE de 0,122, y un autoencoder con la misma arquitectura de decoder y latente de 64 llegaba a 0,0003.

## Resultados comprobados

### Comparación entre regímenes

| Medida | Supervisado | SimCLR |
|---|---|---|
| TwoNN (dimensión intrínseca) | 5,5 | 3,9 |
| Direcciones de PCA para el 95 % | 3 | 71 |
| NC1 (varianza intra / entre formas) | 0,02 | 19 |
| Direcciones del jacobiano para el 95 % | 8 | 8 |
| Varianza de los datos en esas 8 direcciones | 0,3 % | 1,7 % |
| Poda mínima: jacobiano / PCA / canales | 64 / 128 / 512 | 32 / 128 / 384 |
| Vecinos mutuos con el mundo | 0,132 | 0,133 |
| Sondas lineales: forma / pared / orientación | 1,00 / 0,95 / 0,79 | 0,89 / 0,71 / 0,20 |

Entre los dos modelos: vecinos mutuos 0,047 (azar 0,004), CKA 0,15, R² de una rotación 0,04 y de un mapa afín 0,37. Detalle e interpretación en el documento de la hipótesis platónica.

### Controles

- **Las direcciones del jacobiano son del encoder:** con dos decoders del mismo encoder, sus 8 primeras direcciones forman 8,9° (83° al azar).
- **El jacobiano completo depende mucho del decoder:** entre esos dos decoders, error relativo de 0,89 y 57° entre espacios tangentes en imagen. Comparar jacobianos completos entre regímenes no es informativo con estos decoders.
- **El paseo original no aportaba nada:** el jacobiano solo en los embeddings reales da las mismas direcciones (0,5°-2,4° en las seis primeras).
- **`captured_energy` mayor que 1 es ruido:** con el jacobiano exacto, las 32 primeras direcciones contienen el 99,9 % de `‖J‖²`; el exceso viene de estimar `‖J‖_F` con 32 sondas (±7 %).

## El manifold walk

### Qué fallaba

Con la dirección fija entre recálculos, la proyección `knn` converge al punto fijo `z* = m + a·v·(1−β)/β`. El avance cae con razón `1−β` (comprobado: 0,6-0,77 con β = 0,5 y 0,82-0,85 con β = 0,2).

### Qué se cambió

Opciones nuevas en la configuración, sin cambiar el comportamiento anterior: `tangent: "data"` (dirección por la SVD de `J·U` en el plano local de los datos), `projection: "normal"` (corrección solo perpendicular a ese plano) y las métricas `progress_ratio`, `step_ratio`, `distance_from_start` y `nearest_real_distance`.

### Resultados completos (200 puntos, 40 pasos, paso 40)

| | Supervisado, original | Supervisado, corregido 6 dim. | Supervisado, sin corrección | SimCLR, corregido 6 dim. |
|---|---|---|---|---|
| Avance / paso previsto | ~0 | 0,50 | 1,00 | 1,00 |
| Distancia al dato más cercano | — | 1,9 | 7,2 | 15,6 |
| `cycle_error` | 1,6 | 2,1 | 6,5 | 7,7 |
| LPIPS por paso | 0,000 | 0,042 | 0,010 | 0,000 |
| Direcciones recorridas para el 95 % | 8 | 75 | 121 | 112 |

- **Supervisado:** el paseo corregido de 6 dimensiones recorre escenas reconocibles (cambia sobre todo el color de la pared y el objeto) cerca de los datos.
- **SimCLR:** avanza pero se aleja de los datos, y la imagen no cambia. Solo un 6-15 % de la sensibilidad de su decoder está en el plano local de los datos.
- Las direcciones de los paseos corregidos **no sirven para podar** (hacen falta 256-384): son las de muchos planos locales distintos. Sí sirven como medida de cuánto cambia el plano local a lo largo del manifold.

### Geodésicas

- **Supervisado:** la geodésica del decoder cambia la imagen un 9-18 % menos que la recta y de forma más uniforme; entre formas distintas todo camino cruza un hueco (islas por forma).
- **SimCLR:** incluso la recta entre imágenes que difieren en un solo factor pasa lejos de los datos. No se usan para comparar regímenes.

## En marcha

Nada. Todas las ejecuciones han terminado.

## Pendiente

Sin entrenamientos largos:

1. **Poda:** exigir también un acuerdo mínimo con el clasificador (por defecto 0,99).
2. **Métricas:** subir `n_probes`, cambiar `image_share` por un cociente con nombre claro y añadir una medida tipo R² (con las direcciones de los paseos corregidos salen cocientes de hasta 12), quitar `dim_rel_0.01` (saturado).
3. Repetir la poda y los factores de todos los modelos con ese código, para que sean comparables.

Necesitan visto bueno, por uso de GPU:

| Qué | Tiempo |
|---|---|
| Encoder con etiquetas aleatorias y su decoder | 2,5-4 h |
| SimCLR sin volteo horizontal | ~4 h |
| Otra semilla de cada encoder | ~1 h supervisado, ~4 h SimCLR |
| Encoders supervisados en otros factores | ~1 h cada uno |

## Dónde está cada cosa

### Scripts

| Script | Qué hace |
|---|---|
| `scripts/walk_3dshapes.py` | Paseo, dimensiones y figuras |
| `scripts/prune_3dshapes.py` | Poda y paseo de validación |
| `scripts/factors_3dshapes.py` | Qué direcciones codifican cada factor |
| `scripts/collapse_3dshapes.py` | Neural collapse |
| `scripts/geodesic_3dshapes.py` | Geodésicas |
| `scripts/compare_3dshapes.py` | Comparación entre modelos y con los factores reales, sondas lineales |

Todos procesan los modelos de la configuración del paseo, o los indicados con `--model`, y se niegan a escribir en una carpeta con resultados hechos con otros parámetros.

### Configuraciones del paseo

| Archivo | Variante (`walk_name`) |
|---|---|
| `config_3dshapes_manifold_walk.yaml` | `v1_blend05`: original |
| `config_3dshapes_manifold_walk_tracked.yaml` | `tracked_blend02` |
| `config_3dshapes_manifold_walk_data.yaml` | `data_tangent_normal`: corregido, 10 dimensiones |
| `config_3dshapes_manifold_walk_data_free.yaml` | `data_tangent_free`: sin corrección |
| `config_3dshapes_manifold_walk_data6.yaml` | `data_tangent6_normal`: corregido, 6 dimensiones |
| `config_3dshapes_manifold_walk_real_points.yaml` | `real_points`: sin paseo |

### Resultados

```
results/manifold_walk/<modelo>/<variante>/                  paseo
results/manifold_walk/<modelo>/<variante>/prune/            poda
results/manifold_walk/<modelo>/<variante>/prune/factors/    factores
results/manifold_walk/<modelo>/collapse/
results/manifold_walk/<modelo>/geodesics/geodesic_v1/
results/manifold_walk/comparisons/v1_blend05/               comparación entre modelos
results/manifold_walk/logs/
```

La carpeta antigua `results/manifold_walk/supervised_shape_n50000_avgpool` es una copia de las dos primeras variantes del supervisado y se puede borrar cuando se cierre el kernel del notebook.

## Cautelas

- Una sola semilla de cada encoder: parte de las diferencias entre regímenes podría ser variabilidad entre entrenamientos.
- Los decoders reconstruyen mal (MSE 0,056-0,063); todo lo que depende de ellos describe lo que estos decoders pueden convertir en imagen.
- Los embeddings de referencia son el 4 % de la rejilla de 3D Shapes.
- El comportamiento de SimCLR depende de sus aumentaciones.
