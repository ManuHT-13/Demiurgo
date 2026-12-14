import argparse
import time

import numpy as np
import pandas as pd
import torch

from comun import DISPOSITIVO, RAIZ, Encoder, cargar_config, fijar_semilla, ruta_salida
from e10_geo import CAPAS_CONV, acierto_balanceado, cargar_todo, metrica_desde_rasgos, perdida_geo

# E11: poda de canales que conserva la métrica inducida (E9).
# Se quitan canales de c1-c4 (la misma fracción en cada capa, sin reentrenar) eligiéndolos por distintos criterios.
# Sin etiquetas: magnitud (|gamma| del último BatchNorm del bloque), activación media, azar, y dos de E9:
#   geometria_local: cuánto cambia G de la propia capa al quitar el canal (G - j_k j_kᵀ, en forma cerrada)
#   geometria_emb: cuánto cambia G en emb al poner el canal a cero
# Con etiquetas (techo de referencia): oraculo, cuánto baja el acierto en validación al poner el canal a cero.
# G se calcula sobre las 256 caras de entrenamiento fijas de E10 y sus 8 vecinas.

CRITERIOS = ["azar", "magnitud", "activacion", "geometria_local", "geometria_emb", "oraculo"]


class Mascaras:
    def __init__(self, red):
        self.m = {c: torch.ones(getattr(red, c)[4].num_features, device=DISPOSITIVO) for c in CAPAS_CONV}
        for c in CAPAS_CONV:
            getattr(red, c).register_forward_hook(lambda mod, ent, sal, c=c: sal * self.m[c][None, :, None, None])

    def reiniciar(self):
        for m in self.m.values():
            m.fill_(1)


@torch.no_grad()
def rasgos_todas(red, imgs):
    acts = {}
    h = imgs
    for c in CAPAS_CONV:
        h = getattr(red, c)(h)
        acts[c] = h.mean(dim=(2, 3))
    acts["emb"] = red.emb(acts["c4"])
    return acts


@torch.no_grad()
def G_emb(red, vecindarios_img):
    n, m = vecindarios_img.shape[:2]
    z = torch.cat([rasgos_todas(red, vecindarios_img[i:i + 64].flatten(0, 1))["emb"] for i in range(0, n, 64)])
    return metrica_desde_rasgos(z.view(n, m, -1))


@torch.no_grad()
def acierto(red, grupo, imgs, y):
    logits = torch.cat([red(imgs[i:i + 1000])[grupo].float() for i in range(0, len(imgs), 1000)])
    return acierto_balanceado(logits, y)


@torch.no_grad()
def puntuar(red, mascaras, grupo, vec_img, val_img, y_val):
    n, m = vec_img.shape[:2]
    acts = [rasgos_todas(red, vec_img[i:i + 64].flatten(0, 1)) for i in range(0, n, 64)]
    G0 = G_emb(red, vec_img)
    base_val = acierto(red, grupo, val_img, y_val)
    rng = np.random.default_rng(0)
    puntos = {}
    for c in CAPAS_CONV:
        z = torch.cat([a[c] for a in acts]).view(n, m, -1).float()
        C = z.shape[-1]
        J = z[:, 1:] - z[:, :1]
        G = J @ J.transpose(1, 2)
        Gn = metrica_desde_rasgos(z)
        local = torch.stack([perdida_geo(metrica_quitando(G, J[:, :, k]), Gn) for k in range(C)])
        emb, oraculo = [], []
        for k in range(C):
            mascaras.m[c][k] = 0
            emb.append(perdida_geo(G_emb(red, vec_img), G0).item())
            oraculo.append(base_val - acierto(red, grupo, val_img, y_val))
            mascaras.m[c][k] = 1
        puntos[c] = {"azar": rng.random(C), "magnitud": getattr(red, c)[4].weight.abs().cpu().numpy(),
                     "activacion": z[:, 0].mean(0).cpu().numpy(), "geometria_local": local.cpu().numpy(),
                     "geometria_emb": np.array(emb), "oraculo": np.array(oraculo)}
    return puntos


def metrica_quitando(G, j):
    G = G - j[:, :, None] * j[:, None, :]
    return (G / G.diagonal(dim1=1, dim2=2).sum(1)[:, None, None].clamp(min=1e-12)).flatten(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_poda.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(0)
    t0 = time.time()

    # solo se dejan en la GPU las imágenes que hacen falta (la GPU se comparte con otros entrenamientos)
    x, etiquetas, train, val, test, vecindarios = cargar_todo(cfg)
    vec_img = x[vecindarios.flatten()].float().div(255).view(*vecindarios.shape, 3, 64, 64)
    val_img, test_img = x[val].float().div(255), x[test].float().div(255)
    y = {g: (etiquetas[g][val], etiquetas[g][test]) for g in etiquetas}
    del x
    torch.cuda.empty_cache()

    filas = []
    for nombre, spec in cfg["modelos"].items():
        grupo = spec["grupo"]
        red = Encoder({grupo: len(cfg["grupos"][grupo])}).to(DISPOSITIVO)
        red.load_state_dict(torch.load(RAIZ / spec["ruta"], map_location=DISPOSITIVO))
        red.eval()
        mascaras = Mascaras(red)
        y_val, y_test = y[grupo]
        puntos = puntuar(red, mascaras, grupo, vec_img, val_img, y_val)
        G0 = G_emb(red, vec_img)
        base = acierto(red, grupo, test_img, y_test)
        print(nombre, "puntuado", f"{time.time() - t0:.0f}s", "acierto sin podar", round(base, 4), flush=True)
        for fraccion in cfg["fracciones"]:
            for criterio in CRITERIOS:
                mascaras.reiniciar()
                for c in CAPAS_CONV:
                    quitar = np.argsort(puntos[c][criterio])[:int(round(fraccion * len(puntos[c][criterio])))]
                    mascaras.m[c][torch.from_numpy(quitar).to(DISPOSITIVO)] = 0
                filas.append({"modelo": nombre, "grupo": grupo, "fraccion": fraccion, "criterio": criterio,
                              "test": acierto(red, grupo, test_img, y_test), "test_sin_podar": base,
                              "geo_emb": perdida_geo(G_emb(red, vec_img), G0).item()})
        tabla = pd.DataFrame(filas)
        tabla.round(4).to_csv(ruta_salida(cfg, "resultados", "poda.csv"), index=False)

    resumen = tabla.pivot_table(index="fraccion", columns="criterio", values="test", aggfunc="mean")[CRITERIOS]
    print(resumen.round(4).to_string())
    print(tabla.pivot_table(index="fraccion", columns="criterio", values="geo_emb", aggfunc="mean")[CRITERIOS].round(3).to_string())
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
