# Resultado: la rotación de Plato's Key no ve la información escondida; la blanqueada sí

**Fecha:** 2026-12-02 · Detalle completo en [docs/2026-12-02-stitching-rotacion-blanqueada.md](../docs/2026-12-02-stitching-rotacion-blanqueada.md)

![Stitching por profundidad](stitching_rotacion_blanqueada.png)

## Qué se hizo, en una línea

Se cortó una red a mitad de su cadena y se pegó en otra (stitching), traduciendo sus activaciones con un mapa en forma cerrada. Después se midió si la receptora seguía acertando.

## Los resultados guapos

1. **La rotación de Plato's Key se queda corta.** En `block3`, el especialista en el color del suelo contiene el color de la pared al 99,7 % (sonda lineal). Cosido con Procrustes en el especialista en la pared, este solo acierta el **33,5 %**.
2. **Blanquear antes de rotar lo recupera casi todo: 93,8 %.** Sigue siendo una sola SVD en forma cerrada, pero cada dirección pesa por su correlación con la otra red y no por su varianza.
3. **Gana incluso al mapa afín por mínimos cuadrados (59 %),** que es el mejor mapa lineal en error. Minimizar el error no es lo mismo que dejar las activaciones donde la receptora las sabe leer.
4. **Ninguna rotación recupera lo que el donante tiró (Ananke).** En las capas finales el especialista ya ha descartado el otro color (sonda: 14 %) y ningún mapa pasa del 39 %.
5. **Una red sin entrenar es mejor donante en profundidad que un especialista:** 98 % frente a 39 % en el embedding, porque no ha aprendido a descartar nada.

**Controles:** con una rotación aleatoria queda en el azar (≈0,10), y coser una red consigo misma da 1,00.

**Por qué importa:** es la versión *funcional* de lo del 1 de diciembre (el supervisado esconde los factores que no son su objetivo en direcciones de poca varianza). Otra red puede *usar* esa información, pero un mapa ponderado por varianza no la encuentra. En LLMs, Plato's Key dice que la rotación blanqueada rara vez ayuda; aquí ayuda muchísimo. Hipótesis: el blanqueado importa cuando los modelos tienen objetivos distintos (especialistas), y poco entre generalistas parecidos.

**Cautela:** es un piloto con dos especialistas, ambos de color, una semilla y una CNN pequeña a 32 px.

## Siguientes pasos, por orden

1. **Segunda semilla** de los dos especialistas (`spec_floor_hue_s1`, `spec_wall_hue_s1`). El entrenamiento se cortó al cerrar el portátil; hay que relanzarlo (abajo).
2. **Barrido de muestras con ridge:** de 25 a 5.000 imágenes emparejadas, con varios eps (blanqueado) y ridge (afín), más un afín reescalado a la covarianza de B. Comprueba si el afín pierde porque encoge la varianza y cuántas parejas hacen falta. Script listo, sin ejecutar.
3. **El experimento que une las dos partes:** Wasserstein Procrustes sin parejas sobre las redes blanqueadas. A y B ven imágenes distintas; cada una se blanquea con sus propias estadísticas (no necesita parejas) y la rotación sale del transporte óptimo, con varios arranques (identidad, aleatorios y Gromov-Wasserstein) elegidos por el coste de transporte. Se compara con el 93,8 % emparejado. Script listo; la primera prueba no llegó a terminar.
   - **Si se acerca:** TFG con historia completa (alinear redes sin parejas, gracias al blanqueado).
   - **Si no:** el resultado emparejado sigue siendo un capítulo sólido, y la diagnosis (¿falla la optimización o el problema no es identificable?) se mide comparando el coste del oráculo con el encontrado.
4. Resto del zoo (forma, orientación, generalista multitarea) y repetir con las ResNet-18 de la otra máquina (supervisado frente a SimCLR).
5. Demiurgo v0: hub con GCCA, que es la versión multimodelo de la rotación blanqueada.

## Cómo relanzar

Con el Python de miniforge (`C:\ProgramData\miniforge3\python.exe`; el entorno `demiurgo` de este portátil no tiene h5py ni sklearn) y `PYTHONPATH=src`:

```
python scripts/stitch_small_cnn.py --threads 4 train --only spec_floor_hue_s1 spec_wall_hue_s1
python scripts/stitch_small_cnn.py stitch
python scripts/unpaired_small_cnn.py --seeds 0 1 sweep
python scripts/unpaired_small_cnn.py --seeds 0 1 wasserstein
```

En este portátil (i5 de 2 núcleos, sin GPU), cada especialista tarda unos 11 min con 4 hilos.
