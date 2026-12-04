# Intervalos bootstrap (2,5-97,5 %) sobre pares para el piloto de CelebA con varias semillas.
# Uso: python celeba_intervalos.py salidas_celeba_semillas
# Los pares comparten receptores y donantes, así que los intervalos son algo optimistas.
import sys

import numpy as np
import pandas as pd

carpeta = sys.argv[1]
rng = np.random.default_rng(0)


def intervalo(valores, n=2000):
    valores = np.asarray(valores, dtype=float)
    valores = valores[~np.isnan(valores)]
    medias = [rng.choice(valores, len(valores)).mean() for _ in range(n)]
    return f"{valores.mean():.2f} [{np.percentile(medias, 2.5):.2f}, {np.percentile(medias, 97.5):.2f}] (n={len(valores)})"


for nombre, columnas in [("transferencia_sondas", ["contenido_donante", "solo_etiquetas", "procrustes", "blanqueada", "aleatoria"]),
                         ("transferencia_stitching", ["procrustes", "blanqueada", "aleatoria"])]:
    t = pd.read_csv(f"{carpeta}/resultados/{nombre}.csv")
    print("\n==", nombre)
    for capa in ["c3", "c4"]:
        for cat in ["tareas distintas", "sin_entrenar -> especialista", "autoencoder -> especialista", "misma tarea, otra semilla"]:
            sub = t[(t.capa == capa) & (t.categoria == cat)]
            print(capa, cat)
            for col in columnas:
                if col in sub and sub[col].notna().any():
                    print(f"   {col:18s}", intervalo(sub[col]))
        # media de cada red sin entrenar por separado
        sub = t[(t.capa == capa) & (t.categoria == "sin_entrenar -> especialista")]
        print(capa, "por red sin entrenar:", sub.groupby("A")[["procrustes", "blanqueada"]].mean().round(2).to_dict("index"))
        if "solo_etiquetas" in t:
            d = t[(t.capa == capa) & (t.categoria == "tareas distintas")]
            exceso = d.procrustes - d.solo_etiquetas
            print(capa, "exceso procrustes - solo_etiquetas:", intervalo(exceso), "positivo en", (exceso > 0).sum(), "de", len(exceso))
    # ¿gana la media de los donantes entrenados a cada red sin entrenar? (por receptor y capa)
    for mapa in ["procrustes", "blanqueada"]:
        entrenados = t[t.categoria == "tareas distintas"].groupby(["B", "capa"])[mapa].mean()
        control = t[t.categoria == "sin_entrenar -> especialista"].set_index(["B", "capa", "A"])[mapa]
        gana = [entrenados[b, c] > v for (b, c, a), v in control.items() if (b, c) in entrenados]
        print(f"{mapa}: entrenados > sin entrenar en {sum(gana)} de {len(gana)} (receptor x capa x semilla del control)")
