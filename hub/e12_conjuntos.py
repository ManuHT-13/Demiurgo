import itertools

import pandas as pd
import torch
from scipy.stats import spearmanr

from comun import DISPOSITIVO, RAIZ, Encoder, cargar_config, ruta_salida
from e10_geo import CAPAS_CONV, acierto_balanceado, cargar_todo, metrica_desde_rasgos, perdida_geo
from e11_poda import rasgos_todas
from mapas import cka_lineal

# E12: ¿sirve E9 para elegir qué redes combinar en un conjunto, sin etiquetas?
# Para cada par de especialistas en boca: ganancia del conjunto (media de logits) sobre el mejor de los dos, en test,
# frente a medidas sin etiquetas: distancia de E9 por capa (256 caras de train y sus vecinas), CKA en emb y desacuerdo
# de las predicciones sobre las caras de validación (sin usar sus etiquetas).

cfg = cargar_config("config_conjuntos.yaml")
x, etiquetas, train, val, test, vecindarios = cargar_todo(cfg)
vec_img = x[vecindarios.flatten()].float().div(255)
val_img, test_img = x[val].float().div(255), x[test].float().div(255)
y_test = etiquetas["boca"][test]
del x
torch.cuda.empty_cache()


@torch.no_grad()
def describir(red):
    n, m = vecindarios.shape
    acts = [rasgos_todas(red, vec_img[i:i + 576]) for i in range(0, len(vec_img), 576)]
    G = {c: metrica_desde_rasgos(torch.cat([a[c] for a in acts]).view(n, m, -1)) for c in CAPAS_CONV + ["emb"]}
    emb_val = torch.cat([rasgos_todas(red, val_img[i:i + 1000])["emb"] for i in range(0, len(val_img), 1000)])
    logits_val = torch.cat([red(val_img[i:i + 1000])["boca"].float() for i in range(0, len(val_img), 1000)])
    logits_test = torch.cat([red(test_img[i:i + 1000])["boca"].float() for i in range(0, len(test_img), 1000)])
    return {"G": G, "emb_val": emb_val.float(), "pred_val": logits_val > 0, "logits_test": logits_test}


modelos = {}
for nombre, ruta in cfg["modelos"].items():
    red = Encoder({"boca": 3}).to(DISPOSITIVO)
    red.load_state_dict(torch.load(RAIZ / ruta, map_location=DISPOSITIVO))
    modelos[nombre] = describir(red.eval())
    modelos[nombre]["acierto"] = acierto_balanceado(modelos[nombre]["logits_test"], y_test)
    print(nombre, round(modelos[nombre]["acierto"], 4), flush=True)

filas = []
for a, b in itertools.combinations(modelos, 2):
    ma, mb = modelos[a], modelos[b]
    # los logits se estandarizan antes de promediar para que ninguna red domine por escala
    za = ma["logits_test"] / ma["logits_test"].std(0)
    zb = mb["logits_test"] / mb["logits_test"].std(0)
    conjunto = acierto_balanceado(za + zb, y_test)
    fila = {"A": a, "B": b, "acierto_A": ma["acierto"], "acierto_B": mb["acierto"], "conjunto": conjunto,
            "ganancia": conjunto - max(ma["acierto"], mb["acierto"]),
            "desacuerdo": (ma["pred_val"] != mb["pred_val"]).float().mean().item(),
            "cka_emb": cka_lineal(ma["emb_val"], mb["emb_val"])}
    for c in CAPAS_CONV + ["emb"]:
        fila[f"e9_{c}"] = perdida_geo(ma["G"][c], mb["G"][c]).item()
    filas.append(fila)
pares = pd.DataFrame(filas)
pares.round(4).to_csv(ruta_salida(cfg, "resultados", "pares.csv"), index=False)

pd.set_option("display.width", 250)
print(pares.sort_values("ganancia", ascending=False).round(4).to_string(index=False))
predictores = ["desacuerdo", "cka_emb"] + [f"e9_{c}" for c in CAPAS_CONV + ["emb"]]
print("\nSpearman con la ganancia del conjunto (36 pares; positivo = predice más ganancia cuanto más distintas):")
for p in predictores:
    signo = -1 if p == "cka_emb" else 1
    print(f"  {p:12s} {signo * spearmanr(pares[p], pares.ganancia)[0]:+.3f}")
# ¿qué par elegiría cada medida, y cuánto gana?
print("\npar elegido por cada medida (el más distinto) y su ganancia:")
for p in predictores:
    fila = pares.loc[pares[p].idxmin() if p == "cka_emb" else pares[p].idxmax()]
    print(f"  {p:12s} {fila.A} + {fila.B}: ganancia {fila.ganancia:+.4f}, conjunto {fila.conjunto:.4f}")
print(f"  {'mejor posible':12s} ganancia {pares.ganancia.max():+.4f}; media de todos los pares {pares.ganancia.mean():+.4f}")
