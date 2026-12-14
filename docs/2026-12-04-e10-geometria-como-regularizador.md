# E10: la métrica inducida de E9 como regularizador en CelebA (prueba de concepto)

**Fecha:** 2026-12-04 · Sigue a [2026-12-03-demiurgo-hub-ronda2.md](2026-12-03-demiurgo-hub-ronda2.md) (anexo B.4: E9 en CelebA). Código en [hub/e10_geo.py](../hub/e10_geo.py), comprobaciones en [hub/e10_comprobar.py](../hub/e10_comprobar.py), config [hub/config_geo.yaml](../hub/config_geo.yaml), salidas en `hub/salidas_geo/`.

## Resumen del día

| Experimento | Resultado |
|---|---|
| Plan original: geometría de A (pelo) en c3, todas las etiquetas (3.1) | **No ayuda.** Geo ≈ scratch ≈ control; la tarea satura en una época |
| Lo mismo con 300 o 1.000 etiquetas (3.2) | **No ayuda** de forma significativa (+0,1 a +0,5 puntos) |
| **Maestro de boca → alumno con la mitad de canales, geometría en emb, pocas etiquetas (3.3)** | **Ayuda mucho:** +9,2 / +8,7 / +2,0 puntos sobre scratch con 300 / 1.000 / 5.000 etiquetas (p ≤ 0,02). Empata con la destilación de logits. El control (geometría de una red aleatoria) hunde al alumno 4,5 puntos |
| Ablación: vecinas al azar en lugar de vecinas del manifold (3.3) | **Igual de bien.** El efecto es relacional, no de la estructura local del manifold |
| Poda guiada por E9 (3.4) | Gana a la poda por magnitud en pelo, pierde en boca |
| Elegir pares para un conjunto con E9 (3.4) | Predice la ganancia (Spearman 0,52), pero no mejor que el desacuerdo entre predicciones |

**Pregunta.** E9 predice qué donantes transfieren bien en c1-c3 (Spearman 0,70-0,83 con Procrustes). ¿Sirve también para guiar el entrenamiento? Es decir, ¿acerca más rápido o mejor a un especialista en boca (B) imponerle en c3 la métrica inducida de un especialista en pelo (A)?

## 1. Diseño

### Regularizador

L_geo = 1 − cos(G_B, G_obj), con el coseno calculado por cara y promediado.

- **G** es la métrica de E9 en CelebA en su versión validada (vecinos, cruda). Para cada cara base x y sus K = 8 vecinas x_k (las más cercanas en píxeles reducidos a 16×16):
  - J = [h_c3(x_k) − h_c3(x)]_k, de tamaño K × d;
  - G = J Jᵀ, de tamaño 8 × 8, normalizada por su traza.
- **h_c3** es la salida de c3 promediada en el espacio (128 dimensiones), como en el resto del TFG.
- **G_obj** se calcula una sola vez, con la red objetivo en modo evaluación, sobre **256 caras de entrenamiento fijas** (semilla 0, las mismas en todas las ejecuciones).
- **En cada paso** se usan 32 de esas 256 caras con sus vecinas: 288 imágenes más por paso. Para que esa pasada no cambie las medias de BatchNorm que usa la evaluación, se hace con momento 0.
- **Normalización: traza.** Es la de E9. El coseno ya no depende de la escala, así que da lo mismo que Frobenius.
- **El regularizador solo constriñe la geometría en esas 256 caras y en las 8 direcciones de cada una.** Es una decisión de coste y estabilidad.

**Por qué no el sketch (opción A) ni la G completa en píxeles.** JᵀJ con J = ∂h_c3/∂x es una matriz de 12.288 × 12.288 por cara. El sketch reduce el lado de salida (RᵀJ), pero G sigue viviendo en el espacio de píxeles y no cabe ni se puede comparar entera. Además, E9 no se validó así, sino en las direcciones del manifold. Por eso uso la **opción B (diferencias finitas)**, pero con las direcciones que usó E9 (diferencias con caras vecinas reales) en lugar de direcciones aleatorias:

- G = J Jᵀ en esas direcciones es exactamente JᵀJ restringida al subespacio tangente que marcan las vecinas, con diferencias finitas de paso igual a la distancia a la vecina (secantes, como en E9);
- cuesta una pasada hacia delante más (y su retropropagación) por imagen, sin VJPs ni dobles derivadas.

**Comprobaciones** (`python e10_comprobar.py`, todas correctas):

| Comprobación | Resultado |
|---|---|
| 1 − cos tras rotar c3 con una ortogonal aleatoria | 0,0 |
| 1 − L_geo frente a `similitud` de E9, pelo/boca | 0,7511 y 0,7511 |
| Ídem, pelo/red sin entrenar | 0,4732 y 0,4732 |
| L_geo de una red consigo misma | 0,0 |
| Gradiente de L_geo | llega a c1-c3; no a c4, emb ni la cabeza |
| B con ancho 0,5 | c3 de 64 dimensiones, G sigue siendo 8 × 8 |

### Condiciones

A es el especialista en pelo con la misma semilla que B (A_s para la semilla s; se entrenan aquí, con el mismo bucle). La red del control usa semilla 100 + s y no se entrena.

| # | Condición | Inicio | Regularizador |
|---|---|---|---|
| 1 | scratch | aleatorio | — |
| 2 | backbone | pesos de A (c1-c4 y emb; cabeza nueva) | — |
| 3 | geo | aleatorio | L_geo hacia A en c3 |
| 4 | backbone_geo | pesos de A | L_geo hacia A en c3 |
| 5 | control | aleatorio | L_geo hacia una red sin entrenar en c3 |

**Cross-arch.** B tiene todos los canales a la mitad (16-32-64-128; 0,36 M parámetros frente a 1,27 M). Se repiten las condiciones 1, 3 y 5. A y la red del control no cambian. Backbone no es posible.

### Hiperparámetros (iguales en todas las condiciones)

- **Datos:** CelebA 64×64, 54.257 caras de entrenamiento (un tercio, como en el TFG). Validación: 5.000 caras de la partición "anclas" del piloto. Test: las 9.962 de "eval".
- **Entrenamiento:** 5 épocas, lote 256, Adam con lr 1e-3, float16 con GradScaler, `pos_weight` por atributo (tope 10). Sin aumento de datos.
- **Métrica:** acierto balanceado medio de Smiling, Mouth_Slightly_Open y High_Cheekbones.
- **Retención:** (acierto − 0,5) / (techo − 0,5), con techo = acierto final medio de scratch (misma arquitectura).
- **λ:** 1,0 elegido a priori. Barrido {0,1, 1, 10} en geo con semilla 0. Solo se cambia λ si otro valor supera a 1,0 **en validación** en más de 0,5 puntos de acierto final.
- **Evaluación:** cada 2 pasos hasta el 40, cada 10 hasta el 200 y después cada 25, más el final de cada época (una época son 212 pasos).
- **Medidas en cada evaluación:** acierto en validación y test, pérdidas y distancia geométrica de B a A en las 256 anclas (en todas las condiciones, como diagnóstico).
- **Tiempo:** solo cuenta el entrenamiento, con sincronización de CUDA; la evaluación queda fuera.
- **FLOPs:** contados con `torch.utils.flop_counter` en un paso de cada condición (adelante + atrás).

### Medidas previas de coste (40 pasos, GTX 1660 SUPER)

| | ms/paso | s/época | GFLOPs/paso |
|---|---|---|---|
| ancho 1, sin L_geo | 122 | 26 | 81 |
| ancho 1, con L_geo | 227 | 48 | 147 |
| ancho 0,5, sin L_geo | 51 | 11 | 20 |
| ancho 0,5, con L_geo | 96 | 20 | 37 |

**El regularizador multiplica el coste por paso por 1,85.** Para acelerar en wall-clock, geo tiene que llegar al umbral en menos de ~54 % de los pasos de scratch.

## 2. Predicción (escrita antes de entrenar)

Punto de partida: en el piloto, boca llega a 0,88 de acierto balanceado tras la primera época y a 0,89 al final. **La tarea satura pronto**, lo que deja poco margen al regularizador y condiciona los criterios:

- el umbral del 90 % del acierto final de scratch es ≈ 0,80, y scratch lo cruzará en la primera cuarta parte de la época 1;
- por eso registro también un umbral más exigente, fijado ahora: 0,5 + 0,95 × (final de scratch − 0,5) ≈ 0,87.

Predicciones concretas (medias sobre 3 semillas):

1. **Scratch:** acierto final en test de 0,89 ± 0,01. Cruza 0,80 en menos de 60 pasos (< 0,3 épocas).
2. **Backbone:** cruza 0,80 en menos de la mitad de pasos que scratch. Acierto final a ±0,5 puntos de scratch: los pesos de A aceleran, pero no suben el techo.
3. **Geo frente a scratch:**
   - **Pasos hasta el umbral:** como mucho un 20 % menos que scratch. Probabilidad de que la diferencia sea significativa: ~30 %.
   - **Wall-clock hasta el umbral:** peor que scratch (≥ 1,4×). Para ganar en tiempo haría falta reducir los pasos a la mitad, y no lo espero.
   - **Acierto final:** a ±0,5 puntos de scratch.
4. **Geo frente a backbone:**
   - **Velocidad:** geo es más lento hasta el umbral.
   - **E2 (final ≥ backbone − 1 punto):** se cumplirá casi seguro, porque todas las condiciones saturan cerca de 0,89. Con esta tarea, E2 no es informativo y no lo contaré como éxito salvo que backbone supere a scratch al final.
5. **Control:** a ±0,5 puntos de scratch en acierto final. Geo frente a control: diferencia de menos de 10 pasos hasta el umbral, sin significación. Probabilidad de que E4 salga significativo: ~25 %.
6. **Backbone+geo frente a backbone:** sin diferencia (±0,3 puntos). B empieza con la geometría de A, así que L_geo arranca en 0 y solo frena la deriva.
7. **Geometría:**
   - scratch acaba a una distancia L_geo de A de 0,15-0,30 (pelo y boca del piloto: 0,25);
   - geo la baja por debajo de 0,10;
   - control acaba lejos de A (> 0,3).
   Si geo no logra bajar L_geo, el experimento no prueba nada y lo diré.
8. **Cross-arch:** geo ≈ scratch en ancho 0,5, igual que en la misma arquitectura. No espero que la geometría pase entre arquitecturas mejor de lo que pasa dentro de una.

**Resultado global más probable:**

| Resultado | Probabilidad |
|---|---|
| Geo ≈ scratch ("E9 predice post-hoc, no guía") | ~55 % |
| Geo > scratch pero ≈ control | ~20 % |
| Éxito por E1 o E4 | ~25 % |

**Aviso estadístico, escrito antes de ver datos.** Con 3 semillas:

- el Wilcoxon pareado no puede bajar de p = 0,25 (bilateral), así que nunca dará p < 0,05;
- el IC bootstrap sobre 3 diferencias excluye el 0 en cuanto las 3 tienen el mismo signo, lo que bajo la hipótesis nula pasa 1 de cada 4 veces;
- el único test con potencia real es la t pareada, y con 2 grados de libertad.

Por eso informaré de los tres, pero solo daré por significativo lo que pase la t pareada.

**Decisión tras escribir lo anterior (antes de entrenar): 6 semillas (0-5) por condición, en lugar de 3.** Cada ejecución cuesta pocos minutos. Con 6 semillas, el Wilcoxon pareado ya puede llegar a p = 0,03, y el IC bootstrap deja de ser equivalente a "todas del mismo signo". Las comparaciones pareadas usan las 6 semillas. Las predicciones de arriba no cambian.

**Añadido durante el smoke test (tras ver la semilla 0 de scratch, backbone, geo y backbone_geo):** el acierto en test de una misma red oscila ±0,01 de una evaluación a otra en las épocas 3-5. Además del acierto final (la medida principal, que no cambia), se da como medida secundaria la **media de las evaluaciones de la última época**. Se añadió al ver ese ruido, no al ver qué condición sale favorecida.

## 3. Resultados

### 3.1 Plan original (todas las etiquetas, A = pelo, c3): no ayuda

Ejecutado con la semilla 0 (5 condiciones y barrido de λ) y scratch con las semillas 1-2. Las semillas 1-5 del resto se pararon para dedicar la GPU a los regímenes de abajo, y el escenario cross-arch de este plan no se llegó a correr. Acierto en test final (semilla 0):

| Condición | Final | Paso en que cruza 0,80 | L_geo a A (c3) |
|---|---|---|---|
| scratch | 0,891 | 24 | 0,25 |
| backbone | 0,884 | 24 | 0,21 |
| geo (λ = 1) | 0,891 | 32 | 0,009 |
| backbone_geo | 0,888 | — | 0,005 |
| control | 0,894 | — | 0,008 (a la red aleatoria) |

- **λ:** se queda en 1 (validación 0,890, frente a 0,888 con 0,1 y 0,888 con 10).
- **La tarea satura en la primera época,** así que ni los pesos de A aceleran.
- **El regularizador impone la geometría** (L_geo de 0,25 a 0,009), pero eso no cambia el acierto, y el control queda igual.
- **Coste:** ×1,85 por paso. Geo cruza el umbral más tarde y tarda más del doble de tiempo.
- **Cumplimiento de la predicción:** coincide con la sección 2 (Geo ≈ Scratch ≈ Control).

### 3.2 Pocas etiquetas, A = pelo, c3 (`config_geo_pocas.yaml`): no ayuda

Escenario: B ve 1.000 o 300 caras etiquetadas, y el regularizador actúa sobre 2.048 caras sin etiquetar; 1.000 pasos y 3 semillas. Acierto en test en el punto de mejor validación:

| | 1.000 etiquetas | 300 etiquetas |
|---|---|---|
| scratch | 0,809 | 0,788 |
| control | 0,810 | 0,782 |
| geo | 0,814 | 0,788 |
| backbone | 0,830 | 0,798 |
| geo − scratch (t pareada) | +0,5 (p = 0,41) | +0,1 (p = 0,83) |

- **El +1,25 de la semilla 0 no se repitió.**
- **Los pesos de A sí ayudan** (+2,1 puntos con 1.000 etiquetas), pero su geometría en c3 no.
- **La geometría en c3 del autoencoder tampoco ayuda** (1 semilla: 0,814).

### 3.3 Maestro → alumno de otra arquitectura con pocas etiquetas (`config_geo_maestro.yaml`): ayuda mucho

Montaje:
- **Maestro:** especialista en boca con todas las etiquetas (scratch_s{0,1,2} de 3.1, ancho completo).
- **Alumno:** mitad de canales, 1.000 etiquetas.
- **Regularizador:** G de E9 (vecinas en píxeles, como siempre) en **emb** o en c3, sobre caras sin etiquetar.
- **KD:** destilación de logits clásica, sobre las mismas caras sin etiquetar y con el mismo peso, como referencia.
- **Precisión:** float32, porque la red estrecha da NaN en float16 en esta GPU.

3 semillas; acierto en test en el punto de mejor validación:

| Condición | Acierto |
|---|---|
| control en emb (G de una red sin entrenar) | 0,735 ± 0,018 |
| scratch | 0,779 ± 0,007 |
| geo del maestro en c3 | 0,808 ± 0,003 |
| KD (logits) | 0,866 ± 0,004 |
| **geo del maestro en emb** | **0,867 ± 0,005** |

Comparaciones pareadas por semilla:

| Comparación | Diferencia | Por semilla | p |
|---|---|---|---|
| geo emb − scratch | **+8,7 puntos** | +9,3 / +9,0 / +7,8 | 0,003 |
| geo emb − control | **+13,2 puntos** | +13,6 / +15,2 / +10,8 | 0,010 |
| geo emb − KD | +0,1 puntos | −0,2 / +0,3 / +0,1 | 0,61 |
| geo c3 − scratch | +2,8 puntos | | 0,015 |

**Lectura.**
- **La métrica inducida en emb transfiere tanto como la destilación de logits.** Lo hace entre arquitecturas distintas, solo con caras sin etiquetar y sin usar la cabeza del maestro.
- **El control confirma que lo que importa es qué geometría se impone:** la de una red sin entrenar hunde al alumno.
- **En c3 se transfiere mucho menos.** La información de la tarea está en la geometría de las capas profundas, justo donde E9 predecía peor la transferencia de Procrustes.

**Número de etiquetas del alumno** (geo y KD en emb; 3 semillas; acierto en test en el punto de mejor validación):

| Etiquetas | scratch | KD | geo en emb | geo − scratch (p) | geo − KD (p) |
|---|---|---|---|---|---|
| 300 | 0,776 | 0,869 | **0,867** | **+9,2** (0,004) | −0,2 (0,57) |
| 1.000 | 0,779 | 0,866 | **0,867** | **+8,7** (0,003) | +0,1 (0,61) |
| 5.000 | 0,846 | 0,869 | **0,866** | **+2,0** (0,020) | −0,3 (0,57) |

- **La ganancia crece cuantas menos etiquetas tiene el alumno.** Con 300 etiquetas, el alumno (con la mitad de canales) llega a 0,867, cerca del 0,891 de la red grande con 54.257 etiquetas.
- **En los tres casos, geo empata con la KD.**

**Ablación: ¿importa que las direcciones sean del manifold?** (`config_geo_maestro_azar.yaml`; las 8 "vecinas" de cada cara pasan a ser caras al azar; 1.000 etiquetas, emb.)

| Semilla | Vecinas del manifold | Vecinas al azar |
|---|---|---|
| 0 | 0,865 | 0,872 |
| 1 | 0,872 | 0,867 |
| 2 | 0,863 | 0,867 |
| media | 0,867 | 0,869 (p = 0,63) |

**No importa.** Lo que se transfiere es la geometría relacional del maestro en emb: cómo coloca unas caras respecto a otras, a través de G = J Jᵀ normalizada. La parte local de E9 (direcciones tangentes al manifold) no es la responsable. Con vecinas al azar, el método se parece a la destilación relacional conocida (RKD, Park et al., 2019), y así hay que presentarlo.

**Maestro de otra tarea** (el especialista en pelo; geometría en emb; 1.000 etiquetas; 3 semillas): **0,747 ± 0,004**.
- frente a scratch: −3,3 puntos (p = 0,03);
- frente al control: +1,2 puntos (p = 0,45), indistinguible.

La geometría de un maestro de otra tarea perjudica al alumno igual que la de una red sin entrenar. No transfiere entre tareas.

El informe con todos los experimentos del día está en [2026-12-04-informe-geometria-para-entrenar.md](2026-12-04-informe-geometria-para-entrenar.md).

### 3.4 Otros usos de E9 probados el mismo día

- **Poda de canales sin reentrenar** (`e11_poda.py`; 2 modelos distintos por tarea, porque el entrenamiento es determinista y boca/scratch_s0 y pelo_s0/donante_pelo_s0 son bit a bit el mismo modelo):
  - quitar los canales que menos cambian la G en emb gana a la poda por magnitud de γ en **pelo**: al 25 %, 0,847 frente a 0,780 y 0,796 frente a 0,754;
  - en **boca** pierde: al 50 %, 0,755 frente a 0,798;
  - E9 local (G de la propia capa) no sirve;
  - el "oráculo" por canal suelto no es un buen techo.
- **Elegir pares para un conjunto** (`e12_conjuntos.py`; 28 pares de especialistas en boca):
  - la distancia de E9 en c4 predice la ganancia del conjunto (Spearman 0,52), casi como el desacuerdo de las predicciones (0,54), que es igual de barato;
  - no lo supera, y las ganancias son menores de 1 punto.
- **Defecto encontrado por el camino:** la red con la mitad de canales da NaN en c3 en float16 en la GTX 1660. El escenario cross-arch de 3.1 habría fallado así.

## 4. Reproducibilidad

Todo se ejecuta desde `hub/` con `python <script>`. Entorno: PyTorch 2.13 + CUDA, GTX 1660 SUPER. El entrenamiento es determinista: misma semilla, mismos pesos.

| Qué | Comando | Salidas |
|---|---|---|
| Comprobaciones del regularizador | `python e10_comprobar.py` | (pantalla) |
| Plan original (smoke, λ y semillas) | `bash e10_lanzar.sh` (se paró tras la elección de λ) y `python e10_geo.py --semillas 1 2 --condiciones scratch` | `salidas_geo/` |
| Figuras y tablas del plan original | `python e10_analisis.py` | `salidas_geo/figuras`, `salidas_geo/resultados` |
| Pocas etiquetas, A = pelo | `python e10_geo.py --config config_geo_pocas.yaml --n_etiquetas {300,1000} --semillas 0 1 2 --condiciones scratch backbone geo control` (y `geo_ae backbone_ae` con la semilla 0) | `salidas_geo_pocas/` |
| Resumen de pocas etiquetas | `python e10_pocas_resumen.py --config config_geo_pocas.yaml` | `salidas_geo_pocas/resultados` |
| Maestro → alumno | `python e10_geo.py --config config_geo_maestro.yaml --n_etiquetas {300,1000,5000} --ancho 0.5 --semillas 0 1 2 --condiciones scratch kd`, y con `--capa emb` (o `c3`) `--condiciones geo_maestro control` | `salidas_geo_maestro/` |
| Ablación con vecinas al azar | `python e10_geo.py --config config_geo_maestro_azar.yaml --n_etiquetas 1000 --ancho 0.5 --semillas 0 1 2 --capa emb --condiciones geo_maestro` | `salidas_geo_maestro_azar/` |
| Maestro de otra tarea (pelo) | `python e10_geo.py --config config_geo_maestro.yaml --n_etiquetas 1000 --ancho 0.5 --semillas 0 1 2 --capa emb --condiciones geo` | `salidas_geo_maestro/` |
| Poda | `python e11_poda.py` (config `config_poda.yaml`, ~1 h con la GPU compartida) | `salidas_poda/` |
| Conjuntos | `python e12_conjuntos.py` (config `config_conjuntos.yaml`) | `salidas_conjuntos/` |

**Checkpoints:** se guardan todos en `<salidas>/modelos/`. Las curvas completas (acierto en validación y test, tiempo, GFLOPs y distancias geométricas por evaluación) están en `<salidas>/curvas/*.csv`, con un `.json` por ejecución.

**Incidencias:**
- el primer intento de KD falló por usar `binary_cross_entropy` sobre probabilidades en float16, y se cambió a la versión con logits (log en `salidas_geo_pocas/logs/maestro_fallo_bce.log`);
- la red estrecha da NaN en float16, por eso los experimentos del maestro van en float32;
- los tiempos de reloj del piloto con pocas etiquetas están contaminados, porque compartió la GPU con la poda y los conjuntos.
