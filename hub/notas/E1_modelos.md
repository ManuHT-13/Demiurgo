# E1. Modelos base

**Fecha:** 2026-12-02 · **Tiempo:** ~13 min de entrenamiento (≈2,7 min por modelo) + 2 min de extracción + decoders (ver tiempos.csv)

## Qué se hizo

- **Entrenados aquí** (CNN de 4 bloques + embedding de 128, 64×64, 3 épocas, Adam 1e-3, fp16):
  `forma_s0`, `forma_s1`, `color_s0`, `color_s1` (tono del objeto), `escala_orient` (dos cabezas).
- **Reutilizados de `main`** (ResNet18, solo extracción): `r18_forma` (supervisado en forma, 50k imágenes), `r18_simclr` (SimCLR, 50k) y `r18_aleatorio` (etiquetas aleatorias, memoriza 512 imágenes).
- **No entrenados:** autoencoder, CNN con etiquetas aleatorias, red sin entrenar y el juez de 6 factores. Se paró E1 a petición para terminar el experimento con lo que había. El control de etiquetas aleatorias lo cubre `r18_aleatorio`.
- **Juez sustituto (`JuezCompuesto`):** las cabezas de `forma_s0`, `color_s0` y `escala_orient`, y para suelo y pared el prototipo de color más cercano en una zona fija de la imagen. Sobre imágenes reales de evaluación acierta suelo, objeto, escala, forma y orientación al 100% y la pared al 99,4%.
- **Embeddings:** 5 capas por modelo (promedio espacial), en `float16`, en `salidas/embeddings/<modelo>/<capa>_<split>.npy`. En las ResNet, c1 = stem, c2 = layer1, c3 = layer2, c4 = layer3 y emb = layer4 (512).
- **Decoders:** solo para los receptores que se usan en E3 (`r18_simclr`, `r18_forma`, `forma_s0`, `forma_s1`, `color_s0`), en la capa media (c3) y la final (emb), con 4 épocas. Resultados en `salidas/resultados/e1_decoders.csv` y `figuras/e1_reconstrucciones.png`.

## Puerta

| Modelo | Factor | Acierto en evaluación |
|---|---|---|
| forma_s0 / forma_s1 | forma | 1,00 / 1,00 |
| color_s0 / color_s1 | tono del objeto | 1,00 / 1,00 |
| escala_orient | escala, orientación | 1,00, 1,00 |
| r18_forma (de main) | forma | 1,00 (test de su partición) |
| r18_aleatorio (de main) | forma con etiquetas reales | 0,25 (azar; casi todo predice la clase 3) |

**Se cumple:** cada especialista acierta su factor y el de etiquetas aleatorias no generaliza.

## Problemas encontrados y corregidos

1. **Fuga con las ResNet:** 1.044 anclas y 983 imágenes de evaluación estaban entre las imágenes de entrenamiento de las ResNet. Se marcaron como excluidas (`e0_preparar.py --excluir`). Quedan 8.956 anclas y 9.017 imágenes de evaluación.
2. **Orden sesgado:** el subconjunto estaba ordenado como el h5 (por tono del suelo), así que "los primeros n" de cualquier split solo contenían un par de tonos de suelo. Ahora `indices_split` devuelve un orden aleatorio fijo. Los embeddings se extrajeron de nuevo después de ambos arreglos y antes de cualquier análisis.
3. Las curvas de entrenamiento de E1 se midieron con la partición anterior a la exclusión. No afecta: los modelos de E1 solo ven el split de entrenamiento.
