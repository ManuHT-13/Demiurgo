# Idea: coordenadas pequeñas y explicables a partir del manifold walk

**Fecha:** 2026-12-01 · **Estado:** idea, sin implementar

## La idea

Usar lo que se ve al recorrer el manifold (qué direcciones del embedding cambian cosas importantes de la imagen) para construir **unas pocas coordenadas nuevas, una por cada cosa que cambia**: color de la pared, del suelo y del objeto, tamaño, forma y orientación. El embedding pasaría de 512 dimensiones a unas 6-10, y cada una tendría un significado.

Así el manifold walk dejaría de ser solo una herramienta de exploración y pasaría a **guiar la construcción de una representación pequeña e interpretable**.

## De dónde sale

- El paseo corregido (`tangent: "data"`, `projection: "normal"`, 6 dimensiones locales) sí recorre el manifold: avanza al 50-60 % del paso previsto, se mantiene a unas 2 distancias típicas de los datos y pasa por escenas reconocibles.
- La poda con las direcciones del jacobiano en los datos reales muestra que el decoder solo usa de verdad unas 64 de las 512 direcciones, y no son las de mayor varianza.
- El análisis de factores muestra en qué direcciones cambia la imagen cada factor.

## Lo que hay que tener en cuenta

**1. Con direcciones rectas no basta: hacen falta coordenadas curvas.**
En cada punto el manifold ocupa unas 6 direcciones, pero cambian a lo largo del recorrido y entre todas ocupan unas 75. Además, una misma dirección mezcla factores: la primera del jacobiano lleva a la vez color de pared y orientación. Una dirección fija por factor solo funcionaría si el manifold fuera plano. Lo que se busca es un **mapa no lineal**: una red pequeña de 512 a k coordenadas.

**2. No reduce el encoder, sino la representación.**
La ResNet seguiría calculando sus 512 dimensiones; el mapa se añade al final. Reducir la red en sí requeriría reentrenarla o podarla por dentro.

**3. Sin una pista, el desenredado no está garantizado.**
Locatello et al. (2019, *Challenging common assumptions in the unsupervised learning of disentangled representations*) demostraron que, sin supervisión ni sesgos, no se puede asegurar que cada coordenada acabe correspondiendo a un factor. Aquí la pista sería el **jacobiano del decoder medido con el paseo**: por ejemplo, exigir que cada coordenada nueva mueva la imagen de forma independiente de las demás.

3D Shapes tiene una ventaja clave: los factores se conocen, así que se puede **evaluar** si cada coordenada corresponde a uno (métricas DCI o MIG) sin usarlos para entrenar.

## Plan en tres escalones

| Paso | Qué | Para qué | Coste |
|---|---|---|---|
| **A. Base lineal** | Dentro de las 64 direcciones del jacobiano, buscar la rotación que mejor separa los factores (por ejemplo, con ICA) | Ver hasta dónde llega lo lineal; previsiblemente se quede corto por la curvatura | Bajo, minutos |
| **B. Mapa no lineal** | Entrenar una red pequeña de 512 a k dimensiones con el decoder congelado: pérdida de reconstrucción más una penalización para que las coordenadas muevan la imagen de forma independiente, usando las direcciones del paseo | La reducción explicable | Medio: una red pequeña sobre embeddings, minutos de entrenamiento |
| **C. Comprobación** | Recorrer cada coordenada nueva y ver qué cambia en la imagen; medir DCI y MIG con los factores reales; comparar supervisado y SimCLR | Demostrar que es explicable y conectarlo con la hipótesis platónica | Bajo |

## Riesgos

- **Alcance:** el paso B es casi un mini-proyecto.
- **El decoder del supervisado reconstruye mal** los colores y el suelo (MSE 0,062), así que las coordenadas de esos factores saldrán flojas. Con SimCLR debería funcionar mucho mejor.
- **Medir con lo que se optimiza:** si la penalización usa las direcciones del paseo, hay que evaluar las coordenadas con medidas independientes (factores reales, imágenes).

## Relación con la hipótesis platónica

Si las coordenadas aprendidas para el supervisado y para SimCLR acaban correspondiendo a los mismos factores, sería un indicio de que los dos regímenes, aunque organicen el embedding de forma distinta, contienen la misma estructura del mundo. Si no, se vería qué factores representa cada uno y cuáles no.

## Trabajo relacionado

- **GANSpace** (Härkönen et al., 2020): direcciones de PCA en el espacio latente de una GAN que producen cambios interpretables.
- **SeFa** (Shen y Zhou, 2021, *Closed-form factorization of latent semantics in GANs*): direcciones semánticas a partir de los pesos de la primera capa del generador. Encaja con lo observado aquí: la primera capa del decoder amplifica ×26-51 justo las direcciones del jacobiano.
- **Hessian penalty** (Peebles et al., 2020): penaliza que las coordenadas interactúen en la salida del generador; es una forma de la penalización del paso B.
- Locatello et al. (2019), citado arriba, sobre los límites del desenredado sin supervisión.

## Propuesta de orden

Hacer el paso A con el supervisado mientras se completa el análisis de SimCLR, y los pasos B y C directamente con los dos modelos.
