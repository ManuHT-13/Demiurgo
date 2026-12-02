# Demiurgo: secuencia de experimentos

Documento operativo para el agente y para ti. Resume el orden de trabajo, qué se guarda en cada paso y cuándo parar. La explicación completa de ideas está en `demiurgo_tfg.md` (secciones 5, 6, 7, 14 y 15).

## Pregunta central

¿En qué capas de dos o más redes de visión se puede transferir un factor de un modelo a otro con un mapa lineal cerrado (Procrustes ortogonal con escala), se puede predecir dónde sin etiquetas, y se pueden fusionar varios especialistas en un hub compartido mejor que concatenando?

Dataset: 3D Shapes (480.000 imágenes de 64×64, rejilla completa de factores independientes).

Factores y orden de las etiquetas: tono del suelo (10), tono de la pared (10), tono del objeto (10), escala (8), forma (4), orientación (15).

Targets ideales por factor para el CKA: círculo (cos, sin) para los tres tonos, línea para escala y orientación, one-hot para la forma.

## Reglas generales

1. Primero se mide el hardware (GPU, memoria, núcleos) y se dimensiona todo a partir de eso. Si no hay GPU, se trabaja con un subconjunto de 3D Shapes (por ejemplo 60.000 imágenes, balanceadas por factor) y redes pequeñas.
2. Semillas fijas y registradas. Todo script con argumentos por línea de comandos.
3. Se guardan los embeddings por capa en disco una sola vez (`float16`, `.npy`) y las fases posteriores leen de ahí. Nada se vuelve a extraer.
4. Cada resultado con su control al lado, desde el principio.
5. Un único fichero de configuración con rutas, tamaños y semillas.
6. Las anclas son siempre las mismas imágenes de test para todos los modelos. Separar entrenamiento, ajuste de mapas (anclas) y evaluación, sin solapar.
7. Para cada capa, reducir con pooling global y, si hace falta, PCA a un `k` común (64 a 256).
8. Medir el tiempo de cada fase. Si una fase supera el presupuesto, reducir tamaño y avisar, no seguir a ciegas.

## Estructura sugerida del proyecto

```
demiurgo/
  config.yaml
  datos/            (3D Shapes original, no se toca)
  salidas/
    modelos/        (checkpoints)
    embeddings/     (por modelo y capa)
    resultados/     (tablas csv)
    figuras/
  src/
  scripts/
  notas/
```

## E0. Preparación

- Comprobar hardware y versiones.
- Cargar 3D Shapes, verificar forma de las imágenes y de las etiquetas, y los valores de cada factor.
- Crear particiones: entrenamiento, anclas (unos 5.000 a 10.000), evaluación.
- Prueba de humo: entrenar un modelo durante un epoch y medir el tiempo.

**Salida:** `salidas/resultados/hardware.json` y tiempos por epoch.
**Parar si:** el epoch tarda tanto que el plan completo no cabe. Reducir tamaño de datos o de modelo.

## E1. Modelos base

Entrenar, cada uno con su semilla:

| Modelo | Objetivo |
|---|---|
| Especialista forma (dos semillas) | Clasificar forma |
| Especialista color del objeto (dos semillas) | Clasificar tono del objeto |
| Especialista escala y orientación | Regresión o clasificación de ambos |
| Generalista no supervisado | Autoencoder |
| Etiquetas aleatorias | Mismas imágenes con etiquetas barajadas (control) |

Cada red debe poder devolver las activaciones de todas sus capas. Entrenar un decoder por modelo desde su capa media y otro desde la final.

**Salida:** checkpoints, embeddings por capa de las anclas y de la evaluación, curvas de entrenamiento.
**Puerta:** cada especialista acierta su factor en evaluación; el de etiquetas aleatorias no aprende nada generalizable.

## E2. Qué contiene cada capa

- Sondas lineales de los seis factores por capa y modelo.
- CKA lineal de cada capa con los targets ideales de cada factor, con calibración por permutaciones (hay que comparar contra un nulo, porque el CKA solo puede engañar).
- Mismo cálculo para los controles.

**Salida:** tabla `contenido_por_capa.csv` y figura de contenido y CKA por capa.
**Esperable:** capas finales específicas de su factor, capas medias más generales.

## E3. Alineación emparejada

Para cada par de modelos y de capas:

1. Centrar, PCA a `k` común, Procrustes ortogonal con escala global ajustado con las anclas.
2. **Retrieval top-1 sin etiquetas:** tras mapear z_A(x), ¿el vecino más cercano en los embeddings de B es z_B(x)? Con galería de evaluación.
3. **Transferencia funcional:** sonda entrenada en B aplicada a z_A mapeado, comparada con la sonda de B en sus propios embeddings (techo).
4. **Decoder:** reconstruir con `decoder_B(map(z_A(x)))` y comparar con `decoder_B(z_B(x))` y con `x` (MSE y SSIM).
5. Estabilidad del mapa: ajustar con dos mitades de las anclas y medir ángulos principales entre las dos rotaciones.

**Controles obligatorios:** rotación aleatoria, pares barajados, dos semillas del mismo factor (referencia positiva), modelo de etiquetas aleatorias, otros mapas (ridge, MLP).

**Salida:** `transferencia_por_capa_y_par.csv`, mapas de calor por par.
**Puerta:** el mapa con pares reales supera de forma clara los controles aleatorios. Si las dos semillas del mismo factor no se alinean bien, hay un error de implementación; revisar antes de seguir.

## E4. Cadenas y detección de capas

- Cadena A→B→C frente a A→C directo.
- Puntuar pares de capas sin etiquetas (retrieval, ciclo A→B→A, estabilidad entre mitades) y medir cuánto **predicen** la transferencia real (correlación).
- Comparar con elegir capas por CKA.

**Salida:** tabla de consistencia y figura de correlación.
**Puerta:** ¿predice la puntuación sin etiquetas la transferencia medida? Si no, decirlo tal cual.

## E5. Hub (Demiurgo)

1. Procrustes generalizado de N modelos hacia un consenso, con unas pocas iteraciones.
2. CCA generalizada para separar compartido y privado.
3. Fusión: compartido promediado más privados.
4. Orientar el hub a las coordenadas ideales de los factores.
5. **Baselines:** concatenación de embeddings y mapas directos por pares.
6. **Pruebas:**
   - sonda de los seis factores sobre el espacio fusionado,
   - compacidad (dimensiones necesarias para la misma sonda),
   - plug-in: añadir un modelo nuevo con una sola SVD y comprobar que una cabeza entrenada antes sigue funcionando,
   - redundancia: un modelo duplicado debe quedar casi todo en el compartido.
7. **Forja:** componer el subespacio de color de una imagen con el resto de otra, decodificar y comprobar con clasificadores por factor que solo cambió ese factor.

**Salida:** tablas frente a concatenación y figura de la forja.
**Puerta:** ¿gana a la concatenación en compacidad, interoperabilidad o edición? Si no, se queda con E3 y E4 como núcleo.

## E6. Recorridos del manifold

Con imágenes reales que varían un solo factor, paso a paso (por ejemplo el tono del objeto en sus 10 valores):

- Trayectoria de los embeddings en A, tras el mapa en B, y lo que decodifica B.
- Monotonía, suavidad (longitud y curvatura) y que el resto de factores permanezca constante.
- Distancia de cada punto mapeado al manifold del receptor, como indicador de fiabilidad del decoder.

**Salida:** figuras de trayectorias y tabla de monotonía.

## E7. Variante no emparejada (acotada)

- Wasserstein-Procrustes (Sinkhorn más Procrustes iterados) y Gromov-Wasserstein sobre distancias geodésicas (kNN más Dijkstra).
- Evaluar contra el mapa emparejado como solución correcta.
- Comprobar conectividad del grafo kNN antes de calcular geodésicas.

**Salida:** capítulo corto, positivo o negativo.
**Parar si:** no converge en el presupuesto de tiempo. No debe bloquear E5.

## E8. Opcional: CelebA

Especialistas por grupos de atributos, repetir E3, E4 y E5 con al menos cuatro modelos. Solo si E1 a E5 salieron bien.

## Cuándo parar y avisar

- Una puerta no se cumple: parar, documentar qué pasó y proponer el ajuste, no encadenar fases.
- Un resultado parece demasiado bueno (alineación perfecta en capas finales colapsadas): sospechar de fuga de datos o de un error y revisar antes de continuar.
- Cualquier cosa que implique borrar o sobrescribir algo fuera de `salidas/`.

## Entregables por fase

| Fase | Entregable |
|---|---|
| E1 | Modelos y embeddings guardados |
| E2 | Figura 1: contenido por capa y CKA con el ideal |
| E3 | Figura 2: transferencia por capa y par, con controles |
| E4 | Tabla de consistencia y detección de capas |
| E5 | Librería mínima y figura de fusión frente a concatenación |
| E6 | Figuras de recorridos |
| E7 | Capítulo corto de la variante no emparejada |
