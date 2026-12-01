# Manifold walk y poda del espacio latente

**Fecha:** 2026-12-01

## Qué se ha creado

Dos scripts que trabajan sobre un encoder congelado y el decoder entrenado sobre él:

1. `scripts/walk_3dshapes.py` (**manifold walk**): parte de imágenes reales, se mueve por el espacio latente siguiendo las direcciones en las que el decoder cambia más la imagen y registra qué pasa en cada paso.
2. `scripts/prune_3dshapes.py` (**poda**): usa las direcciones que ha encontrado el paseo para medir cuántas de las 512 dimensiones del embedding usa el manifold, elimina el resto y comprueba con un segundo paseo que no se ha perdido nada importante.

Los dos guardan tablas y figuras listas para mirar.

## Por qué (relación con el TFG)

El embedding `avgpool` de la ResNet-18 tiene 512 dimensiones, pero las imágenes de 3D Shapes se generan con solo 6 factores. Las imágenes reales, vistas por el encoder, forman una superficie curva (el *manifold*) de pocas dimensiones dentro de ese espacio. La pregunta es **cuántas direcciones del espacio de 512 ocupa realmente ese manifold** y si eso cambia según cómo se entrenó el encoder (etiquetas correctas, etiquetas aleatorias o SimCLR).

## Conceptos

### El jacobiano y sus direcciones

El decoder `D` convierte un embedding `z` en una imagen. Su jacobiano `J(z)` dice cuánto cambia cada píxel si mueves `z` un poco en cada dirección.

La descomposición en valores singulares (SVD) de `J` da:

- **`V`**: direcciones del espacio latente, ordenadas de más a menos importantes.
- **`σ`** (valores singulares): cuánto cambia la imagen al moverse por cada una.

Si en un punto solo 8 valores `σ` son grandes, moverse en cualquier otra dirección apenas cambia la imagen: localmente el decoder solo "usa" 8 direcciones. Esas son las **direcciones tangentes** del manifold en ese punto.

El jacobiano completo tiene 12.288 × 512 valores, así que no se construye: se calculan solo sus productos con vectores (`jvp` y `vjp` de `torch.func`) y una SVD aleatorizada obtiene las `k` primeras direcciones.

### El manifold walk

Desde cada imagen de partida:

1. Se calcula la SVD del jacobiano en `z`.
2. Se elige la dirección principal `v1`, cuidando que el signo no se invierta respecto al paso anterior. Se recalcula cada `recompute_every` pasos.
3. Se avanza `z ← z + ε·v1`.
4. Se acerca `z` a los embeddings reales: se mezcla con una media ponderada de sus vecinos más cercanos (`knn_blend` decide cuánto). Sin esto, el paseo se sale de la región donde el decoder ha visto datos.
5. Se decodifica la imagen, se vuelve a pasar por el encoder y se registran las métricas.

### Cuántas dimensiones usa el manifold

En cada paso de cada paseo se suma `V diag(σ²) Vᵀ`, una matriz de 512 × 512. Al final se divide por el número de pasos: es una media de qué direcciones usa el decoder a lo largo de todo lo recorrido. Sus vectores propios son las **direcciones del manifold** y sus valores propios, cuánto pesa cada una.

Contando cuántas hacen falta para acumular el 90, 95 o 99 % del total se obtiene la **dimensión usada según el paseo**.

Se compara con otras dos medidas, porque cada una responde a algo distinto:

| Medida | Qué cuenta |
|---|---|
| **TwoNN** | Grados de libertad del manifold (dimensión intrínseca). Si es curvo, puede ser pequeña aunque ocupe muchas direcciones rectas |
| **PCA** de los embeddings reales | Direcciones en las que se extienden los datos, sin mirar al decoder |
| **Paseo** (jacobiano) | Direcciones en las que moverse cambia la imagen, medidas también en puntos entre imágenes reales |

Una dirección puede tener mucha varianza y no afectar a la imagen, o al revés. Por eso PCA y paseo pueden no coincidir, y esa diferencia ya es un resultado.

### La poda

Podar a `m` dimensiones significa quedarse con las `m` primeras direcciones y sustituir el resto por su valor medio:

```
z_podado = media + P Pᵀ (z − media)      P = las m direcciones elegidas (512 × m)
```

Se comparan cinco formas de elegir las direcciones:

| Método | Direcciones |
|---|---|
| `walk` | Las del paseo |
| `pca` | Las de mayor varianza de los embeddings reales |
| `channels_walk` | Canales sueltos de `avgpool`, ordenados por su peso en las direcciones del paseo |
| `channels_variance` | Canales sueltos, ordenados por su varianza en imágenes reales |
| `random` | Direcciones al azar (control) |

Podar canales es un caso particular: cada canal es una dirección del espacio. La diferencia es que una dirección puede mezclar muchos canales, así que podar direcciones puede quitar mucho más sin perder información.

Para cada método y cada tamaño se mide sobre imágenes de validación:

- **Error de reconstrucción** del decoder.
- **Acuerdo con el clasificador sin podar** y su accuracy (solo encoders supervisados; SimCLR no tiene cabeza de clasificación).
- **TwoNN** del embedding podado.

El tamaño elegido para cada método es el más pequeño cuyo error de reconstrucción no supera en más de `tolerance` (5 %) al del modelo sin podar.

### El paseo de validación

Con el tamaño elegido para `walk`, se repite el paseo desde los mismos puntos, pero **dentro del espacio podado**: el decoder recibe solo las `m` coordenadas conservadas. Si las tiras de imágenes y las métricas se parecen a las del paseo original, lo podado no se usaba. Si el paseo se rompe, se ha podado demasiado.

Los dos paseos empiezan igual pero luego siguen caminos distintos, porque en el espacio podado las direcciones disponibles son otras. Lo que hay que comparar es si las imágenes siguen siendo realistas y si las métricas tienen valores parecidos, no si son idénticas paso a paso.

## Archivos creados y modificados

- `src/demiurgo/analysis/jacobian.py`: SVD aleatorizada y norma del jacobiano sin construirlo.
- `src/demiurgo/analysis/walk.py`: el paseo. Ahora acumula las direcciones tangentes (`tangent_gram`) y registra `captured_energy`.
- `src/demiurgo/analysis/prune.py`: direcciones del paseo y de PCA, bases de los cinco métodos, proyección y un par encoder-decoder que trabaja en el espacio podado.
- `src/demiurgo/analysis/dimension.py`: dimensión local y TwoNN.
- `src/demiurgo/analysis/experiment.py`: pasos comunes a los dos scripts (embeddings, paseos por lotes con caché, tabla por paso).
- `src/demiurgo/analysis/plots.py`: las figuras.
- `src/demiurgo/analysis/loading.py`, `compare.py`, `cache.py`: carga de modelos, comparación entre modelos y caché en disco.
- `scripts/walk_3dshapes.py` y `scripts/prune_3dshapes.py`, con `configs/config_3dshapes_manifold_walk.yaml` y `configs/config_3dshapes_prune.yaml`.
- `scripts/factors_3dshapes.py`: qué direcciones codifican cada factor de 3D Shapes (ver "Qué significan las direcciones").
- `configs/config_3dshapes_manifold_walk_tracked.yaml` y `configs/config_3dshapes_prune_tracked.yaml`: la misma ejecución con `direction: "tracked"` y `knn_blend: 0.2`.
- `tests/test_jacobian.py`, `test_walk.py`, `test_compare.py`, `test_prune.py`: se comprueba todo con un decoder lineal cuyo jacobiano se conoce.

## Cómo ejecutarlo

Desde la raíz del proyecto, primero el paseo y después la poda:

```powershell
python scripts/walk_3dshapes.py --config configs/config_3dshapes_manifold_walk.yaml
python scripts/prune_3dshapes.py --config configs/config_3dshapes_prune.yaml
```

Después, opcionalmente, el análisis de factores, con la misma configuración que la poda:

```powershell
python scripts/factors_3dshapes.py --config configs/config_3dshapes_prune.yaml
```

La poda lee el decoder, los datos y los paseos de la configuración del paseo (`walk_config`), así que no hace falta repetir nada. Para otro modelo, copia las dos configuraciones y cambia `decoder_checkpoint`, los `output_dir` y `walk_config`.

Los cálculos se guardan en `cache_dir`: si se interrumpe, al repetir continúa donde se quedó.

## Qué se guarda y cómo leerlo

### Paseo (`output_dir` de la configuración del paseo)

| Archivo | Contenido |
|---|---|
| `strips/` | Imágenes de cada paseo, de izquierda a derecha |
| `figures/metrics_per_step.png` | Mediana y cuartiles de cada métrica a lo largo del paseo |
| `figures/local_spectrum.png` | Espectro del jacobiano en los puntos de partida y dimensión local |
| `figures/latent_dimensions.png` | Fracción acumulada de las direcciones del paseo y de PCA, con TwoNN |
| `steps.csv`, `dimension.csv`, `walks.npz` | Los datos de las figuras |
| `summary.json` | TwoNN, dimensiones del paseo y de PCA, medianas por paso |

Métricas por paso:

| Métrica | Qué indica |
|---|---|
| `lpips`, `mse` | Cuánto cambia la imagen respecto al paso anterior |
| `ppl_lpips`, `ppl_mse` | Ese cambio dividido por el paso al cuadrado. Picos = zonas donde el manifold es brusco |
| `jacobian_norm` | Sensibilidad total del decoder en ese punto |
| `captured_energy` | Parte de esa sensibilidad que recogen las `k` direcciones calculadas. Si queda claramente por debajo de 1, hay que subir `k`. Puede pasar ligeramente de 1 porque la norma es una estimación |
| `sigma_change` | Cuánto cambian los `σ` entre pasos (suavidad) |
| `direction_cosine` | Parecido con la dirección anterior. Una caída indica que `v1` ha cambiado de dirección al recalcularse |
| `cycle_error` | Distancia entre `E(D(z))` y `z`: si el embedding es coherente con su imagen |
| `projection_shift` | Cuánto ha movido la proyección a los vecinos |
| `negative_fraction` | Parte de `z` con valores negativos, que un embedding real de `avgpool` nunca tiene |
| `residual` | Convergencia de la SVD; cuanto más cerca de 0, mejor |

### Poda (`output_dir` de la configuración de poda)

| Archivo | Contenido |
|---|---|
| `figures/latent_dimensions.png` | Igual que en el paseo, con el tamaño elegido marcado |
| `figures/prune_curves.png` | Error, acuerdo del clasificador y TwoNN frente al número de dimensiones, por método |
| `figures/channel_scores.png` | Importancia de los 512 canales, ordenados |
| `figures/validation_metrics.png` | Métricas del paseo original y del podado, superpuestas |
| `validation_strips/` | Para cada punto, el paseo original arriba y el podado abajo |
| `curves.csv`, `validation_steps.csv` | Los datos de las figuras |
| `bases.npz` | Media y direcciones de cada método, para reutilizarlas |
| `summary.json` | Dimensiones, tamaño elegido por método y comparación de los dos paseos |

## Primera prueba

Una ejecución pequeña (8 puntos, 10 pasos, 500 imágenes de evaluación) con el encoder supervisado de 50.000 imágenes y su decoder dio:

| Medida | Resultado |
|---|---|
| TwoNN | 5,7 |
| Direcciones del paseo para el 90 / 95 / 99 % | 6 / 8 / 13 |
| Direcciones de PCA para el 90 / 95 / 99 % | 3 / 3 / 8 |
| Tamaño mínimo sin perder más del 5 % en reconstrucción | paseo: 64; PCA: 128; canales y azar: 512 |

Lecturas provisionales, pendientes de confirmar con la ejecución completa:

- El manifold ocupa muy pocas de las 512 direcciones, y TwoNN coincide en orden de magnitud con los 6 factores de 3D Shapes.
- Para conservar la reconstrucción, las direcciones del paseo permiten podar más que las de PCA: el jacobiano encuentra mejor lo que usa el decoder.
- Podar **canales** no sirve para reconstruir: incluso conservando 384 de 512, el error casi se duplica, igual que con direcciones al azar. Las 8 direcciones principales del manifold están repartidas entre muchos canales (hacen falta 80 para cubrir la mitad de su peso y 305 para el 90 %), así que cada canal que se quita se lleva un trozo de ellas.
- Para **clasificar**, en cambio, podar canales sí funciona: con los 16 canales de mayor varianza el clasificador coincide al 100 % con el modelo sin podar. La información de la forma está concentrada en pocos canales; el resto de la imagen que el decoder recupera está repartido.
- PCA conserva el acuerdo con el clasificador incluso con 2 dimensiones; las direcciones del paseo necesitan 128. El clasificador y el decoder no usan las mismas direcciones.
- El decoder de este encoder reconstruye mal en general (MSE 0,06; el autoencoder llega a 0,0003), porque un encoder entrenado para `shape` descarta casi todo lo demás. La dimensión medida es la de la información que el encoder conserva.
- `direction_cosine` cae justo en los pasos en los que se recalcula la dirección, y LPIPS da un salto al paso siguiente: `v1` cambia de dirección. La opción `direction: "tracked"` lo suaviza.

## Decisiones de diseño y supuestos

- La dimensión del paseo pesa cada dirección por `σ²`, es decir, por cuánto cambia la imagen al seguirla.
- Las direcciones de los cinco métodos y la media se calculan con embeddings de train; las medidas se hacen con imágenes de validación.
- Al podar, lo eliminado se sustituye por la media, no por cero, porque los embeddings de `avgpool` no están centrados.
- No se reentrena nada: el decoder recibe embeddings podados aunque nunca se entrenó con ellos. Es una cota pesimista de lo que se puede podar.
- `k = 32` direcciones por punto, suficientes si `captured_energy` queda cerca de 1.

## Limitaciones y problemas conocidos

- La SVD es aleatorizada. Con el decoder entrenado converge bien (`residual` de 10⁻⁴), pero conviene revisarlo en cada modelo nuevo.
- Las direcciones del paseo dependen de cómo se entrenó el decoder, no solo del encoder. Para conclusiones sobre el encoder, PCA y TwoNN son más directas; las tres juntas dan la imagen completa.
- El paseo podado sigue otro camino, así que su comparación con el original es cualitativa y estadística, no paso a paso.
- En el espacio podado, `negative_fraction` no tiene sentido (las coordenadas son las de las direcciones conservadas) y `cycle_error` se mide solo sobre esas coordenadas.
- Solo se analiza `avgpool`. Podar canales de capas intermedias reduciría el tamaño de la red, pero no se ha implementado.
- La primera prueba usó muy pocos puntos; sus números son orientativos.

## Resultados de la ejecución completa

Encoder supervisado de `shape` entrenado con 50.000 imágenes y su decoder (`avgpool`). 200 puntos de partida, 40 pasos, 20.000 embeddings de referencia, 2.000 imágenes de evaluación. Se ejecutó dos veces: con la configuración por defecto (`v1`, `knn_blend: 0.5`) y con `tracked` y `knn_blend: 0.2`. Resultados en `results/manifold_walk/supervised_shape_n50000_avgpool` y `..._tracked`.

### Dimensiones y poda

| Medida | `v1`, mezcla 0,5 | `tracked`, mezcla 0,2 |
|---|---|---|
| TwoNN | 5,5 | 5,5 |
| Direcciones del paseo para el 90 / 95 / 99 % | 6 / 8 / 14 | 6 / 9 / 17 |
| Direcciones de PCA para el 90 / 95 / 99 % | 3 / 3 / 8 | 3 / 3 / 8 |
| Poda mínima sin perder más del 5 % en reconstrucción | paseo 64, PCA 128, canales y azar 512 | igual |
| Residuo máximo de la SVD | 0,0009 | 0,0010 |

Las dos ejecuciones encuentran casi las mismas direcciones: los ángulos entre sus 8 primeras son de 0,7° a 5,6° en las siete primeras y 13,5° en la octava. El resultado no depende de cómo se recorre.

### Qué significan las direcciones

`scripts/factors_3dshapes.py` toma 1.000 parejas de imágenes reales por factor que solo difieren en un paso de ese factor (por ejemplo, el color de la pared) y mide el cambio de su embedding `dz` de dos formas:

- **En el embedding:** qué parte de `‖dz‖²` cae en las primeras direcciones.
- **En la imagen:** qué parte de `‖J dz‖²`, el cambio que produce el decoder, viene de esas direcciones.

| Factor | Embedding: 3 de PCA | Embedding: 8 del paseo | Imagen: 3 de PCA | Imagen: 8 del paseo |
|---|---|---|---|---|
| Color del suelo | 67 % | 1 % | 8 % | 69 % |
| Color de la pared | 28 % | 4 % | 1 % | ≈100 % |
| Color del objeto | 64 % | 1 % | 6 % | 73 % |
| Tamaño | 48 % | 1 % | 12 % | 67 % |
| Forma | 98 % | 0,1 % | 95 % | 78 % |
| Orientación | 44 % | 3 % | 3 % | 83 % |

Además, las 3 primeras direcciones de PCA contienen el 95 % de la varianza de los embeddings reales, y las 8 del paseo, el 0,3 %.

**Interpretación.** El encoder, entrenado para clasificar la forma, organiza el embedding en dos partes:

1. **Una parte grande y de pocas dimensiones** (3 direcciones de PCA) que separa las 4 formas. 4 clases en 3 dimensiones es lo que se espera si las clases colapsan a los vértices de un tetraedro (*neural collapse*). Ahí está casi todo el cambio de forma, y es lo que usa el clasificador: con 2 direcciones de PCA acierta igual que con 512.
2. **Una parte pequeña y "escondida"** donde el encoder conserva colores, tamaño y orientación. Estos factores mueven el embedding sobre todo por las direcciones de PCA (su cambio es grande ahí), pero ese movimiento apenas cambia la imagen. Lo que sí cambia la imagen es una componente diminuta en direcciones donde los datos casi no varían, y que el decoder amplifica muchísimo (σ² de hasta 10⁵).

PCA, que solo mira la varianza, no ve esa segunda parte. El paseo por el jacobiano la encuentra, porque mide lo que cambia la imagen. Es la razón por la que la poda con las direcciones del paseo conserva la reconstrucción con 64 dimensiones y la de PCA necesita 128.

Cautelas:

- Un paso de factor no es un cambio pequeño: la aproximación lineal `J dz` explica bien el cambio real de imagen para algunos factores y mal para otros (forma, color de la pared). Las fracciones "en la imagen" describen lo que hace el decoder localmente en la primera imagen de cada pareja.
- Algunas fracciones pasan ligeramente de 1 porque las componentes de fuera de las direcciones elegidas pueden cancelar en parte a las de dentro.
- El decoder de este encoder reconstruye mal en general (MSE 0,06), así que la información "escondida" es limitada, aunque existe.

### Por qué el paseo se para

En las dos ejecuciones, el avance por paso cae casi a cero a partir de los pasos 10-20, aunque las imágenes de algunos puntos sigan cambiando:

| Paso | Avance mediano (`v1`, 0,5) | Avance mediano (`tracked`, 0,2) |
|---|---|---|
| 1 | 0,104 | 0,099 |
| 10 | 0,012 | 0,019 |
| 40 | 0,005 | 0,0003 |

Tiene la misma explicación que lo anterior: las direcciones principales del decoder son justo aquellas en las que los datos reales casi no se extienden. Cada paso por ellas sale de la nube de embeddings, y la proyección a los vecinos lo devuelve. Los dos efectos se equilibran en el borde. En la versión `tracked`, `cycle_error` crece de 1,4 a 6,3: el paseo se aleja de lo que el encoder produce con imágenes reales.

Por tanto, el paseo no recorre el manifold de los datos, sino el borde que lo rodea en las direcciones a las que el decoder es más sensible. Sirve para encontrar esas direcciones, pero sus métricas por paso a partir del paso 10 describen sobre todo puntos detenidos.

## Idea pendiente: suavizar la geometría del encoder

Además de podar, se podría **modificar** el manifold: ajustar el encoder ya entrenado para que su geometría sea más suave en las zonas que recorre el paseo. No está implementado; queda como posible experimento de intervención: ¿qué pasa con la dimensión, la poda y el parecido entre regímenes si se suaviza la representación, y cuánto se pierde en la tarea original?

**Pérdida.** La suavidad se puede escribir como una pérdida derivable. A lo largo de un camino de imágenes `x₀, x₁, x₂…`:

```
curvatura = Σ ‖E(xₜ₊₁) − 2·E(xₜ) + E(xₜ₋₁)‖²
```

Es pequeña si el encoder recorre el camino en línea recta y a velocidad constante, y se reduce directamente con gradiente. El aprendizaje por refuerzo no hace falta para esto; solo tendría sentido para el paseante, como un agente que elige hacia dónde moverse para encontrar zonas irregulares. Aun así, una regla simple (ir hacia donde más cambian los `σ`) sería el primer paso.

**Trampas a evitar.**

- **Colapso:** un encoder constante es perfectamente suave. Hay que anclarlo con su pérdida original (clasificación o SimCLR) y/o penalizar que se aleje de los embeddings originales en imágenes reales.
- **Imágenes inventadas:** las del paseo salen del decoder, que en el encoder supervisado reconstruye mal.
- **Decoder desajustado:** al cambiar el encoder, el decoder deja de corresponderle y habría que reajustarlo, alternando paseo, encoder y decoder.
- **Medir con lo que se modifica:** si se suaviza en los caminos recorridos, el paseo saldrá más suave por construcción. Hay que evaluar en caminos no usados y con medidas que no dependen del decoder (TwoNN, PCA).

**Alternativa con caminos reales.** 3D Shapes es una rejilla completa de factores: existen caminos reales que cambian un solo factor paso a paso (por ejemplo, solo el color del suelo). Penalizar la curvatura del encoder sobre ellos evita el decoder durante el ajuste y deja el paseo como herramienta para medir antes y después. En CelebA esos caminos no existen y haría falta el paseo.

## Siguientes pasos

1. Entrenar los decoders del encoder con etiquetas aleatorias y de SimCLR, y repetir el paseo, la poda y el análisis de factores. La pregunta clave: ¿SimCLR, que no colapsa a 4 clases, guarda colores y orientación en direcciones de mucha varianza en vez de escondidas?
2. Comparar entre regímenes `latent_dimensions.png`, `prune_curves.png` y `factor_subspaces.png`.
3. Comprobar con otra semilla del decoder que las direcciones "escondidas" son del encoder y no del decoder.
4. Probar un paseo que se mueva por las direcciones de PCA o por mezclas de ambas, para recorrer el manifold de los datos en lugar de su borde.
5. Opcional: reentrenar el decoder en el espacio podado para ver cuánto se recupera.
