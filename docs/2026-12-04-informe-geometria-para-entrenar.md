# ¿Sirve la métrica inducida (E9) para entrenar mejor? Informe de los experimentos del 2026-12-04

**Fecha:** 2026-12-04. Sigue a [2026-12-03-demiurgo-hub-ronda2.md](2026-12-03-demiurgo-hub-ronda2.md), donde E9 se validó como predictora de la transferencia en CelebA.

El diseño previo, la predicción escrita antes de entrenar y los comandos exactos están en [2026-12-04-e10-geometria-como-regularizador.md](2026-12-04-e10-geometria-como-regularizador.md). Este documento recoge todos los experimentos del día y lo que se concluye de ellos.

## Respuesta corta

- **Imponer a una red la geometría de otra, tal como se planteó (en c3, desde un especialista de otra tarea), no ayuda.** No ayuda ni con todas las etiquetas ni con pocas, y con 3 semillas no se distingue del control (geometría de una red sin entrenar).
- **Sí ayuda, y mucho, en un caso concreto y general: un maestro de la misma tarea y un alumno de otra arquitectura con pocas etiquetas.** Copiar la métrica del maestro en **emb** sobre caras sin etiquetar sube al alumno:
  - **+9,2 puntos** con 300 etiquetas;
  - **+8,7** con 1.000;
  - **+2,0** con 5.000.
  Es significativo en todas las semillas (p ≤ 0,02). Con 300 etiquetas, el alumno, con la mitad de canales, llega a 0,867, cerca del 0,891 de la red grande entrenada con 54.257.
- **La geometría importa, y en las dos direcciones.** La de una red sin entrenar hunde al alumno 4,5 puntos por debajo de entrenar desde cero; la de un maestro de otra tarea (pelo), 3,3.
- **Tres matices que limitan lo que se puede afirmar:**
  1. Empata con la destilación clásica de logits (KD), así que no la supera.
  2. Funciona igual con caras al azar en lugar de vecinas del manifold. Lo que se transfiere es la geometría relacional del maestro en emb, no la estructura local que mide E9. Se parece a la destilación relacional conocida (RKD).
  3. No transfiere entre tareas: el maestro de pelo perjudica.
- **Otros dos usos de E9 probados:**
  - **Poda de canales:** gana a la poda por magnitud en pelo y pierde en boca.
  - **Elegir qué redes combinar en un conjunto:** predice bien, pero no mejor que el desacuerdo entre predicciones.

## 1. Montaje común

- **Datos:** CelebA 64×64 del piloto. Entrenamiento con 54.257 caras (un tercio, como en el TFG). Validación con 5.000 caras de la partición "anclas". Test con las 9.962 de "eval", que no se usaron para elegir nada.
- **Red:** la CNN del TFG (c1-c4 más emb). El "alumno estrecho" tiene la mitad de canales en todas las capas: 0,36 M parámetros frente a 1,27 M.
- **Tarea B (receptora):** boca (Smiling, Mouth_Slightly_Open, High_Cheekbones). La medida es el acierto balanceado medio.
- **Entrenamiento:** Adam con lr 1e-3, lote 256 y `pos_weight` por atributo, igual en todas las condiciones de cada experimento.
- **El regularizador:** L_geo = 1 − cos(G_alumno, G_objetivo), promediado por cara.
  - G = J Jᵀ normalizada por su traza.
  - J son las diferencias de la capa entre las 8 caras vecinas (en píxeles) y la cara base: la métrica de E9 en CelebA, tal cual.
  - En cada paso se usan 32 caras con sus vecinas (288 imágenes más). G_objetivo se calcula una vez con la red objetivo congelada.
- **Comprobaciones** (`e10_comprobar.py`):
  - L_geo es invariante a rotar la capa (1 − cos = 0,0);
  - reproduce exactamente la similitud de E9 del TFG (0,7511 entre pelo y boca en c3);
  - su gradiente solo llega a las capas hasta la del regularizador.
- **Estadística:** 3 semillas por condición. Diferencias pareadas por semilla con t pareada. Con 3 semillas, el Wilcoxon no puede bajar de p = 0,25, por eso no se usa.
- **Determinismo:** con la misma semilla salen pesos idénticos bit a bit. Por ejemplo, el especialista en boca del piloto y el scratch_s0 de hoy son el mismo modelo.

## 2. Experimento 1: geometría de un especialista en pelo en c3, con todas las etiquetas (no ayuda)

Es el plan original (sección 3.1 del documento de diseño): A es un especialista en pelo y B uno en boca, con la misma arquitectura, 5 épocas y el regularizador en c3.

| Condición (semilla 0) | Acierto final | Media de la última época | Paso en que cruza 0,80 | L_geo a A |
|---|---|---|---|---|
| scratch | 0,891 | 0,892 | 24 | 0,25 |
| backbone (pesos de A) | 0,884 | 0,889 | 24 | 0,21 |
| geo (λ = 1) | 0,891 | 0,890 | 32 | 0,009 |
| backbone + geo | 0,888 | 0,889 | — | 0,005 |
| control (red sin entrenar) | 0,894 | 0,891 | — | — |

- **Scratch con las semillas 0, 1 y 2:** 0,891, 0,890 y 0,881.
- **Elección de λ:** en validación, 0,888 / 0,890 / 0,888 para λ = 0,1 / 1 / 10, así que se queda en 1, como estaba fijado a priori.
- **Coste:** el regularizador multiplica por 1,85 el coste por paso (26 s frente a 48 s por época; 81 frente a 147 GFLOPs por paso).

**Lectura.**
- **Boca satura en menos de una época.** Ni los pesos de A aceleran, y no hay margen que ganar.
- **El regularizador sí impone la geometría** (L_geo pasa de 0,25 a 0,009), pero eso no cambia el acierto, y geo cruza el umbral más tarde.
- **Cumplimiento de la predicción:** era "Geo ≈ Scratch ≈ Control" y se cumplió.

**Lo que no se hizo:** las semillas 1-5 de las demás condiciones y el escenario cross-arch de este plan. Se pararon para dedicar la GPU a buscar un régimen con margen.

Figuras en `hub/salidas_geo/figuras/` (curvas frente a épocas, frente a segundos y frente a GFLOPs, barrido de λ y distancia geométrica).

## 3. Experimento 2: la misma geometría (pelo, c3) con pocas etiquetas (no ayuda)

B ve 300 o 1.000 caras etiquetadas, y el regularizador usa 2.048 caras sin etiquetar; 1.000 pasos y 3 semillas. Acierto en test en el punto de mejor validación:

| | 1.000 etiquetas | 300 etiquetas |
|---|---|---|
| scratch | 0,809 | 0,788 |
| control | 0,810 | 0,782 |
| geo (pelo, c3) | 0,814 | 0,788 |
| backbone (pesos de pelo) | **0,830** | **0,798** |
| geo − scratch | +0,5 (p = 0,41) | +0,1 (p = 0,83) |
| geo − control | +0,4 (p = 0,59) | +0,7 (p = 0,45) |

- **La semilla 0 sola daba +1,25 sobre scratch y +1,5 sobre el control; no se repitió.**
- **Los pesos de pelo sí ayudan** (+2,1 puntos con 1.000 etiquetas, igual en las 3 semillas), pero su geometría en c3 no.
- **El autoencoder de CelebA** (1 semilla): su geometría en c3 tampoco ayuda (0,814), aunque sus pesos sí (0,824).

## 4. Experimento 3: maestro → alumno de otra arquitectura con pocas etiquetas (ayuda mucho)

**Montaje.**
- **Maestro:** especialista en boca entrenado con todas las etiquetas (los scratch_s0-2 del experimento 1, con su misma semilla).
- **Alumno:** la red con la mitad de canales, con 300, 1.000 o 5.000 caras etiquetadas.
- **Imposibilidades:** no se pueden copiar pesos porque las arquitecturas no encajan.
- **Precisión:** float32, porque la red estrecha da NaN en c3 en float16 en esta GPU.
- **Condiciones:**
  - scratch;
  - **KD:** destilación de logits clásica, sobre las mismas caras sin etiquetar y con el mismo peso;
  - geometría del maestro en emb;
  - geometría del maestro en c3;
  - control: geometría de una red sin entrenar en emb;
  - geometría de un maestro de **otra tarea** (el especialista en pelo) en emb.

![Curvas con 1.000 etiquetas](../hub/salidas_geo_maestro/figuras/curvas_n1000.png)

**Con 1.000 etiquetas** (3 semillas; acierto en test en el punto de mejor validación):

| Condición | Acierto | Frente a scratch (puntos, p) |
|---|---|---|
| control: red sin entrenar, emb | 0,735 ± 0,018 | −4,5 (p = 0,04) |
| maestro de pelo, emb | 0,747 ± 0,004 | −3,3 (p = 0,03) |
| scratch | 0,779 ± 0,007 | — |
| maestro de boca, c3 | 0,808 ± 0,003 | +2,8 (p = 0,015) |
| KD | 0,866 ± 0,004 | +8,6 (p = 0,004) |
| **maestro de boca, emb** | **0,867 ± 0,005** | **+8,7 (p = 0,003)** |

**Comparaciones clave del maestro de boca en emb:**

| Comparación | Diferencia | Por semilla | p |
|---|---|---|---|
| frente al control | +13,2 puntos | +13,6 / +15,2 / +10,8 | 0,010 |
| frente a la KD | +0,1 puntos | −0,2 / +0,3 / +0,1 | 0,61 (empate) |

**Maestro de pelo frente al control:** +1,2 puntos (p = 0,45), así que son indistinguibles.

![Acierto frente a etiquetas](../hub/salidas_geo_maestro/figuras/acierto_frente_a_etiquetas.png)

**Según el número de etiquetas:**

| Etiquetas | scratch | KD | geo en emb | geo − scratch (p) | geo − KD (p) |
|---|---|---|---|---|---|
| 300 | 0,776 | 0,869 | **0,867** | **+9,2** (0,004) | −0,2 (0,57) |
| 1.000 | 0,779 | 0,866 | **0,867** | **+8,7** (0,003) | +0,1 (0,61) |
| 5.000 | 0,846 | 0,869 | **0,866** | **+2,0** (0,020) | −0,3 (0,57) |

**Ablación: vecinas del manifold frente a caras al azar** (1.000 etiquetas, emb):

| | Semilla 0 | Semilla 1 | Semilla 2 | Media |
|---|---|---|---|---|
| vecinas en píxeles (E9) | 0,865 | 0,872 | 0,863 | 0,867 |
| caras al azar | 0,872 | 0,867 | 0,867 | 0,869 (p = 0,63) |

**Lectura.**
1. **Con pocas etiquetas, la métrica del maestro en emb transfiere casi todo lo que sabe**, igual que la KD. No se usan sus pesos, ni su cabeza, ni sus logits: solo cómo coloca unas caras respecto a otras.
2. **Importa de quién es la geometría.** La de una red sin entrenar o la de un maestro de otra tarea hunden al alumno por debajo de scratch. Imponer una organización del espacio que no sirve para la tarea estorba más que no imponer nada.
3. **La capa importa.** En c3 se transfiere un tercio de lo que en emb. La información de la tarea está en la geometría profunda.
4. **No hace falta que las caras sean vecinas en el manifold.** El efecto es relacional, no local, así que el método no aprovecha lo específico de E9 (direcciones tangentes) sino la idea general de "copiar la geometría de las representaciones". Es una variante de la destilación relacional (RKD, Park et al., 2019) con una normalización por traza.
5. **No supera a la KD y no transfiere entre tareas.** No hay todavía un caso en el que haga algo que la KD no pueda.

## 5. Experimento 4: poda de canales guiada por E9 (depende de la tarea)

Montaje: se quitan canales de c1-c4 (la misma fracción en cada capa), sin reentrenar. Hay 2 modelos distintos por tarea: el tercero de la config era un duplicado exacto por el determinismo y se descarta. Criterios para elegir qué canales quitar:
- **magnitud:** |γ| del último BatchNorm del bloque (network slimming);
- activación media;
- azar;
- **E9 local:** cuánto cambia G de la propia capa;
- **E9 en emb:** cuánto cambia G en emb al quitar el canal;
- un "oráculo" con etiquetas: caída de acierto al quitar cada canal por separado.

![Poda](../hub/salidas_geo_maestro/figuras/poda.png)

**Diferencia E9 en emb − magnitud, en puntos:**

| Modelo | 25 % quitado | 50 % quitado |
|---|---|---|
| pelo, semilla 0 | +6,8 | +13,2 |
| pelo, semilla 1 | +4,2 | +1,6 |
| boca, semilla 0 | −0,1 | −4,3 |
| boca, semilla 1 | −0,4 | −2,7 |

**Lectura.**
- **E9 en emb es el mejor criterio sin etiquetas en pelo y el segundo en boca.**
- **E9 local no sirve:** es como podar al azar.
- **El oráculo por canal suelto es malo** porque no ve las interacciones entre canales.

**No es inútil, pero tampoco concluyente.** Para saberlo faltan tres cosas:
1. un reajuste corto tras podar;
2. más modelos;
3. comprobar si el modelo podado con E9 conserva **otras** tareas, que sería su ventaja sobre un criterio ligado a la tarea.

## 6. Experimento 5: elegir qué redes combinar en un conjunto (predice, pero no gana al método simple)

Montaje: 28 pares de especialistas en boca de orígenes distintos (scratch, backbone, geo, control, varios λ y semillas del piloto). La ganancia es el acierto del conjunto (media de logits estandarizados) menos el del mejor de los dos.

| Predictor sin etiquetas | Spearman con la ganancia |
|---|---|
| desacuerdo de las predicciones en caras sin etiquetar | **+0,54** |
| distancia E9 en c4 | +0,52 |
| distancia E9 en emb | +0,43 |
| 1 − CKA en emb | +0,42 |
| distancia E9 en c1-c3 | +0,10 a +0,14 |

**Lectura.**
- **E9 en c4 detecta la diversidad útil casi tan bien como el desacuerdo,** que es igual de barato y no necesita vecinas.
- **Las ganancias son pequeñas:** como mucho +0,8 puntos y +0,4 de media, porque los modelos están cerca del techo.

## 7. Qué se puede decir en el TFG

1. **E9 predice, pero copiar la geometría de E9 en capas medias no guía el entrenamiento.** Es el resultado del plan original, documentado con su control y con la predicción escrita antes.
2. **Copiar la geometría de las representaciones profundas de un maestro sí guía, y mucho, cuando faltan etiquetas y no se pueden copiar pesos.** Iguala a la destilación clásica, y el control demuestra que el efecto es específico de la geometría del maestro.
3. **Lo que se transfiere es la geometría relacional, no la local.** Que funcione igual con caras al azar dice que la parte "sobre el manifold" de E9 no es la que aporta al entrenar. Cuadra con E9 como predictor: en CelebA predecía sobre todo porque detectaba a los malos donantes (red sin entrenar, autoencoder), y aquí esos mismos donantes son los que hunden al alumno.

## 8. Limitaciones

- **Un solo conjunto de datos (CelebA) y una sola tarea receptora (boca).**
- **3 semillas por condición;** el plan original se quedó en la semilla 0 para casi todas sus condiciones.
- **Los maestros comparten semilla con el alumno, y el scratch del experimento 1 hace de maestro en el 3.** No hay variación independiente de maestros.
- **λ = 1 en todo,** sin ajustar para los experimentos 2-3: ni para geo ni para la KD.
- **La poda y los conjuntos usan pocos modelos.** La poda no tiene reajuste tras podar.
- **Tiempos de reloj:** son fiables en el experimento 1 y en el 3; en el piloto del experimento 2, los procesos compartieron GPU.

## 9. Siguientes pasos

1. **Buscar el caso en el que la geometría haga lo que la KD no puede:**
   - maestros sin la cabeza de la tarea, por ejemplo uno autosupervisado o entrenado en muchos atributos;
   - tareas del alumno que no existan en el maestro, pero con geometría compatible (atributos correlacionados en lugar de pelo frente a boca);
   - combinar geo y KD.
2. **Variar λ, el número de caras por paso y la capa** (c4, y emb más c4).
3. **Repetir el experimento 3 con otra tarea receptora y otro conjunto de datos.**
4. **Poda:** reajuste corto tras podar y sondas de las otras tareas sobre el modelo podado.

## Archivos

- **Código** (en `hub/`):
  - `e10_geo.py` (todas las condiciones de entrenamiento);
  - `e10_comprobar.py`, `e10_analisis.py`, `e10_pocas_resumen.py`, `e10_figuras_informe.py`;
  - `e11_poda.py`, `e12_conjuntos.py`;
  - `e10_lanzar.sh`.
- **Configs:** `config_geo.yaml`, `config_geo_pocas.yaml`, `config_geo_maestro.yaml`, `config_geo_maestro_azar.yaml`, `config_poda.yaml`, `config_conjuntos.yaml`.
- **Resultados:** `salidas_geo/`, `salidas_geo_pocas/`, `salidas_geo_maestro/`, `salidas_geo_maestro_azar/`, `salidas_poda/`, `salidas_conjuntos/`. Cada una tiene sus curvas (CSV por evaluación), sus checkpoints y sus logs.
