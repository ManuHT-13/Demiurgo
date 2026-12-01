# Resultados interesantes y por dónde tirar

**Fecha:** 2026-12-01

Selección de los resultados con más valor para el TFG, ordenados por solidez, y de las líneas que más merecen la pena a partir de ellos. El detalle de cada resultado está en [Estado actual](2026-12-01-estado-actual.md) y en [¿Convergen las representaciones?](2026-12-01-respuesta-hipotesis-platonica.md).

## Resultados interesantes

### Sólidos: varias medidas independientes coinciden

**1. El supervisado esconde la información que no es la forma.**
Las 3 direcciones de mayor varianza contienen el 93 % de la varianza y separan las 4 formas (colapso, NC1 = 0,02). Pero el modelo también guarda el color de la pared, la orientación y el tamaño, que una sonda lineal lee al 95 %, 79 % y 73 %. Esa información está en direcciones con muy poca varianza (0,3 %) que el decoder amplifica hasta ×51. Lo confirman las sondas, el jacobiano, el análisis de factores, la poda (64 direcciones del jacobiano frente a 128 de PCA) y el control con un segundo decoder.
*Por qué importa:* un modelo entrenado solo para la forma representa bastante más mundo del que necesita, pero de una manera que el análisis por varianza no detecta.

**2. SimCLR deja la información a la vista.**
Su varianza está repartida en unas 70 direcciones, no colapsa por formas (NC1 = 19) y PCA reconstruye casi tan bien como el jacobiano (MSE de 0,066 frente a 0,063 con 16 direcciones).
*Por qué importa:* es el contraste directo con el resultado 1. Con la misma arquitectura y los mismos datos, el objetivo decide si la información se esconde o no.

**3. Los dos se parecen al mundo por igual, pero poco entre sí.**
Vecinos mutuos con los factores reales: 0,132 y 0,133. Entre ellos: 0,047. Ninguna rotación lleva un embedding al otro (R² de 0,04).
*Por qué importa:* es la respuesta a la hipótesis platónica en este entorno. No convergen a una misma representación, sino a proyecciones distintas de la misma realidad.

**4. Las medidas habituales de convergencia no ven la información escondida.**
CKA y los vecinos mutuos están dominados por las direcciones de mucha varianza. En el supervisado, esas son las de la forma, así que la orientación o el color de la pared, que el modelo sí guarda, apenas pesan.
*Por qué importa:* es una aportación metodológica que se puede defender por sí sola. Comparar representaciones solo con CKA o vecinos puede decir que dos modelos son distintos cuando comparten información, o al revés.

### Prometedores: una sola medida o un solo modelo

**5. SimCLR pierde la orientación por el volteo horizontal.**
Sonda de orientación: 0,20 frente a 0,79 del supervisado, con el resto de factores parecidos. El volteo convierte +θ en −θ. Falta el control (SimCLR sin volteo).

**6. Las direcciones que usa el decoder son del encoder.**
Dos decoders de semillas distintas sobre el mismo encoder encuentran las mismas 8 direcciones (8,9° frente a 83° al azar). Solo comprobado en el supervisado.

**7. El manifold del supervisado está en islas, una por forma.**
Cualquier camino entre formas distintas cruza un hueco de unas 5 distancias típicas, incluidas las geodésicas que penalizan salir de los datos. Encaja con el colapso.

**8. En SimCLR, los vecinos en el embedding no son los vecinos en factores.**
La recta entre dos imágenes que solo difieren en un factor pasa a unas 10 distancias típicas de los datos, y el paseo corregido se aleja de ellos sin que la imagen cambie. Posible efecto de la *uniformidad* del aprendizaje contrastivo (Wang e Isola, 2020), sin comprobar.

**9. El plano local cambia mucho a lo largo del manifold.**
Cada punto tiene un plano de 6 dimensiones, pero los paseos corregidos recorren direcciones que ocupan 75 (supervisado) y 112 (SimCLR). Es una medida de curvatura que solo da el paseo.

### Descartados o con poco valor

- **Podar con las direcciones del paseo corregido:** necesita 256-384 direcciones. Para podar, mejor el jacobiano en los datos reales.
- **Comparar jacobianos completos entre modelos:** dos decoders del mismo encoder ya difieren un 89 %, así que no se distingue nada entre regímenes.
- **Geodésicas como comparación entre modelos:** en SimCLR no encuentran caminos por zona de datos. Sí sirven como ilustración en el supervisado.
- **Podar canales:** no sirve para reconstruir; sí para clasificar (16 canales bastan en el supervisado).

## Por dónde tirar

Ordenadas por valor para la pregunta del TFG y coste.

### 1. Encoders supervisados en cada uno de los otros factores

**Qué:** entrenar encoders supervisados en el color de la pared, la orientación, etc. (las configuraciones ya existen) y repetir sondas, factores y comparación.
**Pregunta:** ¿el factor objetivo pasa siempre a las direcciones de mucha varianza y los demás a las escondidas? Si es así, el resultado 1 es una ley general del entrenamiento supervisado, no algo de la forma.
**Coste:** ~1 h por encoder más su decoder y análisis.
**Por qué primero:** convierte el resultado más sólido en uno general, y es barato.

### 2. Una medida de similitud que vea la información escondida

**Qué:** comparar modelos con vecinos o CKA, pero en la métrica que induce el decoder (`JᵀJ`), o tras blanquear el embedding, en vez de en la distancia euclídea.
**Pregunta:** ¿se parecen más el supervisado y SimCLR cuando cada dirección pesa por la información que lleva y no por su varianza?
**Coste:** bajo, todo está en `compare_3dshapes.py`.
**Por qué:** es la versión constructiva del resultado 4. Si la similitud sube mucho, la conclusión sobre Platón cambia.

### 3. Controles de SimCLR

**Qué:** SimCLR sin volteo (para el resultado 5) y medir su uniformidad y alineamiento (Wang e Isola, 2020) para el resultado 8.
**Coste:** ~4 h el entrenamiento; las medidas, minutos.

### 4. Tercer régimen: etiquetas aleatorias

**Qué:** entrenar el encoder con etiquetas aleatorias (50.000 imágenes) y su decoder.
**Pregunta:** ¿qué representa un modelo que memoriza? Si aun así lee los factores con sondas lineales, la información del mundo aparece incluso sin una tarea con sentido.
**Coste:** 2,5-4 h, con el riesgo de que no memorice con 50.000 imágenes.

### 5. Coordenadas pequeñas y explicables

**Qué:** la idea de [interesting/idea-coordenadas-explicables.md](../interesting/idea-coordenadas-explicables.md): construir unas pocas coordenadas, una por factor, guiadas por el jacobiano y el paseo.
**Por qué ahora tiene más sentido:** sabemos que la información está en unas 32-64 direcciones y en qué factores. El paso A (rotación lineal dentro de esas direcciones) es barato.

### 6. Semillas

**Qué:** otra semilla de cada encoder.
**Por qué:** sin esto, cualquier diferencia entre regímenes puede ser variabilidad entre entrenamientos. Imprescindible antes de cerrar conclusiones, no para explorar.

### Lo que dejaría de lado

- **CelebA:** perdería lo que ha hecho posibles los mejores resultados, que los factores reales se conocen. Solo merecería la pena si sobra tiempo al final.
- **Refinar más el manifold walk para podar:** el jacobiano en los datos ya lo hace mejor.
- **Suavizar el encoder durante el paseo:** sigue como idea en [Manifold walk y poda](2026-12-01-manifold-walk-y-poda.md), pero no responde a la pregunta principal.

## Propuesta para las próximas semanas

1. **Esta semana:** líneas 2 y 5A, sin entrenamientos, y los arreglos pendientes de poda y métricas.
2. **En paralelo, por las noches:** línea 1 (dos o tres factores) y la semilla 2 del supervisado.
3. **Después:** líneas 3 y 4.
4. **Antes de escribir conclusiones:** semillas de SimCLR (línea 6).
