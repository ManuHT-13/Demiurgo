# Idea: comprimir el encoder guiándose por el manifold

**Fecha:** 2026-12-01 · **Estado:** idea, sin implementar

## La idea

Usar lo que sabemos de la geometría del manifold (el jacobiano del decoder y el manifold walk) para obtener un **encoder más pequeño y más rápido** que no pierda la información que guarda, también la que está escondida en direcciones de poca varianza.

No se trata de reducir la representación de salida (eso ya se puede hacer proyectando sobre 64 direcciones, ver `src/demiurgo/analysis/prune.py`), sino la propia ResNet: menos canales y menos cálculo.

## Por qué no basta con lo obvio

- **Quitar canales sin más no funciona.** La información de las direcciones importantes está repartida entre los canales de `avgpool`: hacen falta unos 300 para cubrir el 90 % de su peso. Hay que quitar canales y reajustar la red.
- **La compresión habitual borraría la información escondida.** La destilación estándar entrena una red pequeña (el alumno) para imitar los 512 números de la grande (el profesor), midiendo el error con la distancia euclídea. Esa distancia está dominada por las direcciones de mucha varianza; en el encoder supervisado, las de la forma. El alumno aprendería la forma y perdería los colores, el tamaño y la orientación, que pesan muy poco en esa distancia aunque el modelo los guarde (sondas lineales: color de pared 95 %, orientación 79 %).

El jacobiano del decoder dice qué hay que conservar: las direcciones que usa el decoder, aunque varíen poco.

## Método propuesto

1. **Profesor:** el encoder actual y las direcciones importantes del jacobiano (`P`, 512 × 64, en `bases.npz`). Su código comprimido es `c = Pᵀ(z − media)`.
2. **Alumno:** una ResNet más estrecha (por ejemplo, la mitad de canales), o el mismo encoder con canales internos podados.
3. **Pérdida en la métrica del decoder:** comparar lo que dibujaría el decoder en vez de los números:

   ```
   pérdida = ‖D(z_alumno) − D(z_profesor)‖²  (+ acuerdo con el clasificador)
   ```

   Equivale, a primer orden, a medir la diferencia con la métrica `JᵀJ`: las diferencias en direcciones escondidas pero útiles cuentan mucho, y las diferencias en direcciones que el decoder ignora, poco.
4. **Datos:** imágenes reales **más imágenes generadas a lo largo de los paseos corregidos** (`tangent: "data"`, `projection: "normal"`). El paseo aporta ejemplos entre las imágenes reales, que cubren mejor el manifold, como una aumentación que respeta la estructura del mundo.
5. **Variante con poda:** puntuar cada canal interno por cuánto cambia el dibujo al anularlo, medido en imágenes reales y en puntos del paseo; quitar los de menor puntuación y reajustar con la misma pérdida.

## Experimento

Mismo tamaño de alumno en todas las filas:

| Alumno | Pérdida | Datos |
|---|---|---|
| Base 1 | Imitar los 512 números (destilación normal) | Imágenes reales |
| Base 2 | Solo la tarea (clasificar la forma) | Imágenes reales |
| Propuesto | Métrica del decoder | Imágenes reales |
| Propuesto + paseo | Métrica del decoder | Imágenes reales + imágenes del paseo |

Medidas:

- Parámetros y tiempo por imagen.
- Error de reconstrucción del decoder.
- Acuerdo con el clasificador del profesor.
- **Sondas lineales de cada factor:** la medida clave. ¿Se sigue pudiendo leer el color de la pared, el tamaño o la orientación?

**Hipótesis:** las bases conservan la forma pero pierden la información escondida (sus sondas de color y orientación caen), y el método propuesto la conserva. La comparación entre las dos últimas filas dice si los ejemplos del paseo aportan algo frente a usar solo imágenes reales.

## Cautelas

- **El papel del paseo hay que demostrarlo.** Las direcciones importantes salen igual sin paseo: el jacobiano en las imágenes reales da el mismo subespacio (ángulos de 0,5° a 2,4°). Lo que el paseo puede aportar de verdad son los ejemplos intermedios, y eso es lo que mide la última fila.
- **Las imágenes del paseo son dibujos borrosos** del decoder (MSE 0,06). Pueden ayudar a cubrir el manifold o confundir al alumno.
- **La pérdida depende del decoder:** el alumno conservará lo que este decoder sabe dibujar. Con un decoder que reconstruya mejor, el método sería más fuerte.
- **Coste:** cada alumno es un entrenamiento de unos 30-60 minutos; las cuatro filas, unas 3 horas de GPU.

## Por qué merece la pena

- **Aplicación práctica clara:** redes más pequeñas que no pierden lo que saben.
- **Conclusión defendible:** las técnicas de compresión estándar borran la información escondida en direcciones de poca varianza, y medir la geometría del manifold permite conservarla.
- **Conecta con el resto del TFG:** usa el hallazgo principal (información escondida), las sondas, el jacobiano y el paseo corregido.

## Trabajo relacionado

- **Destilación de conocimiento** (Hinton, Vinyals y Dean, 2015): el método habitual de compresión con profesor y alumno.
- **Destilación de representaciones** (Romero et al., 2015, *FitNets*; Tian et al., 2020, *Contrastive representation distillation*): imitan representaciones internas en lugar de salidas.
- **Poda estructurada guiada por sensibilidad** (Molchanov et al., 2017 y 2019): puntuar canales por su efecto en la pérdida; aquí el efecto se mediría en la imagen decodificada.

Relacionada con [idea-coordenadas-explicables.md](idea-coordenadas-explicables.md): las dos usan el jacobiano y el paseo para decidir qué conservar, una en la representación y otra en la red.
