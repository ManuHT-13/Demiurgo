# E2. Qué contiene cada capa

**Fecha:** 2026-12-02 · **Tiempo:** ~25 min (compartiendo GPU con los decoders; 200 permutaciones por CKA)

## Qué se hizo

- **Sonda lineal** (softmax, Adam con 400 pasos y un poco de L2) de los 6 factores, en las 5 capas de los 8 modelos. Se entrena con 20.000 imágenes de entrenamiento y se mide en evaluación. Control: la misma sonda con etiquetas barajadas.
- **CKA lineal** de cada capa con el target ideal de cada factor (círculo para los tonos, línea para escala y orientación, one-hot para la forma), comparado con un nulo de 200 permutaciones (percentil 99).
- Salidas: `resultados/contenido_por_capa.csv`, `figuras/e2_contenido_por_capa.png` y las sondas en `salidas/sondas/` (E3 las reutiliza).

## Resultados clave (sonda; entre paréntesis, CKA)

| Modelo | Capa media (c3) | Capa final (emb) |
|---|---|---|
| forma_s0 | suelo 0,98, pared 0,99, objeto 0,84, escala 0,81, forma 1,00 (0,49), orientación 0,94 | todo al nivel del azar salvo forma 1,00 (0,80) |
| color_s0 | suelo, pared y objeto 1,00; escala 0,35; forma 0,71; orientación 0,53 | solo tono del objeto 1,00 (0,59) |
| escala_orient | suelo 0,89, pared 0,94, forma 0,98, escala y orientación 1,00 | escala y orientación 1,00; forma 0,30 |
| r18_forma | suelo 0,99, pared 1,00, objeto 0,80, forma 0,97 | forma 1,00, **pared 0,90**, orientación 0,70, escala 0,67 |
| r18_simclr | todo ≥ 0,80 | todo 0,65–0,90 salvo **orientación 0,23** |

1. **Capas medias generales, finales específicas.** Es lo esperado y la condición para alinear en profundidad media.
2. **Sonda alta con CKA bajo.** En `forma_s0`, c3, el tono del suelo se lee al 0,98 pero su CKA con el ideal es 0,05. El factor está, pero ocupa una fracción mínima de la varianza: es lo que hace fallar a Procrustes en E3.
3. **La ResNet descarta menos que la CNN pequeña** con la misma tarea (pared y orientación siguen en su embedding).
4. **SimCLR pierde la orientación en la última capa** (0,87 en c4 → 0,23 en emb), mientras conserva el resto. Encaja con la invarianza a sus aumentaciones; falta comprobar en la config qué aumentaciones usó.
5. **Los especialistas en color no construyen bien la forma** (0,70 como mucho; azar 0,25).

## Controles

Las sondas con etiquetas barajadas quedan al nivel del azar en todos los casos (columna `sonda_barajada`). El CKA se da como celda vacía en la figura cuando no supera el percentil 99 del nulo por permutación.

## Qué falló

Nada en E2. Las primeras sondas se habían lanzado con el split sin barajar (sesgo por tono del suelo); se repitió todo tras corregir `indices_split`.
