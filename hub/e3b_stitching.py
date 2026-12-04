import argparse
import time

import numpy as np
import pandas as pd
import torch

from comun import (DISPOSITIVO, FACTORES, RAIZ, AutoencoderCapas, ResNetCapas, apuntar_tiempo, cargar_config, cargar_datos,
                   cargar_encoder, fijar_semilla, indices_split, ruta_salida)
from demiurgo.analysis.stitching import apply_map, fit_map, to_rows

# Stitching real: las activaciones espaciales del donante tras la capa se mapean posición a posición
# (convolución 1x1) y la receptora sigue su propio pase hasta la cabeza.
CAPAS_CORTE = ["c2", "c3", "c4"]
BLOQUES_CNN = ["c1", "c2", "c3", "c4"]
BLOQUES_RESNET = {"c1": "stem", "c2": "layer1", "c3": "layer2", "c4": "layer3", "emb": "layer4"}


class Cosible:
    def __init__(self, cfg, nombre):
        spec = cfg["modelos"][nombre]
        self.modelo = cargar_encoder(cfg, nombre, spec)
        self.es_resnet = isinstance(self.modelo, ResNetCapas)
        self.factores = spec["objetivo"] if isinstance(spec["objetivo"], list) and not spec.get("barajar") else []
        if self.es_resnet and self.factores:
            pesos = torch.load(RAIZ / spec["resnet"], map_location="cpu", weights_only=False)["model_state_dict"]
            self.fc = torch.nn.Linear(512, pesos["fc.weight"].shape[0]).to(DISPOSITIVO)
            self.fc.load_state_dict({"weight": pesos["fc.weight"], "bias": pesos["fc.bias"]})

    @torch.no_grad()
    def hasta(self, x, capa):
        if self.es_resnet:
            r = self.modelo.red
            h = r.maxpool(r.relu(r.bn1(r.conv1((x - 0.5) / 0.5))))
            for c in ["c2", "c3", "c4"]:
                h = getattr(r, BLOQUES_RESNET[c])(h)
                if c == capa:
                    return h
        if isinstance(self.modelo, AutoencoderCapas):
            # solo donante: las convoluciones del encoder hasta la capa (c4 sin ReLU)
            return self.modelo.red.encoder_convs[:2 * BLOQUES_CNN.index(capa) + 2](x)
        h = x
        for c in BLOQUES_CNN:
            h = getattr(self.modelo, c)(h)
            if c == capa:
                return h

    @torch.no_grad()
    def desde(self, h, capa):
        if self.es_resnet:
            r = self.modelo.red
            for c in ["c2", "c3", "c4", "emb"][["c2", "c3", "c4", "emb"].index(capa) + 1:]:
                h = getattr(r, BLOQUES_RESNET[c])(h)
            return {self.factores[0]: self.fc(h.mean(dim=(2, 3)))}
        for c in BLOQUES_CNN[BLOQUES_CNN.index(capa) + 1:]:
            h = getattr(self.modelo, c)(h)
        z = self.modelo.emb(h.mean(dim=(2, 3)))
        return {f: cabeza(z) for f, cabeza in self.modelo.cabezas.items()}


def en_lotes(funcion, x, lote=500):
    return torch.cat([funcion(x[i:i + lote]) for i in range(0, len(x), lote)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--receptores", nargs="*", default=["forma_s0", "color_s0", "escala_orient", "r18_forma"])
    parser.add_argument("--n_ajuste", type=int, default=2000)
    parser.add_argument("--n_eval", type=int, default=2000)
    parser.add_argument("--salida", default="e3b_stitching.csv")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()

    imagenes, etiquetas, particion = cargar_datos(cfg)
    idx_a = indices_split(particion, "anclas")[:args.n_ajuste]
    idx_e = indices_split(particion, "eval")[:args.n_eval]
    a_gpu = lambda idx: torch.from_numpy(imagenes[idx]).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
    x_ajuste, x_eval = a_gpu(idx_a), a_gpu(idx_e)
    y_eval = torch.from_numpy(etiquetas[idx_e]).to(DISPOSITIVO)
    del imagenes

    modelos = {m: Cosible(cfg, m) for m in cfg["modelos"]}
    filas = []
    for receptor in args.receptores:
        rec = modelos[receptor]
        for capa in CAPAS_CORTE:
            h_rec = en_lotes(lambda x: rec.hasta(x, capa), x_ajuste)
            filas_rec = to_rows(h_rec).cpu()
            forma_rec = tuple(h_rec.shape)
            for donante, don in modelos.items():
                h_don = en_lotes(lambda x: don.hasta(x, capa), x_ajuste)
                h_don_eval = en_lotes(lambda x: don.hasta(x, capa), x_eval)
                filas_don = to_rows(h_don).cpu()
                # Control: filas barajadas entre imágenes y posiciones
                barajadas = filas_don[torch.randperm(len(filas_don))]
                mapas = {tipo: fit_map(filas_don, filas_rec, tipo) for tipo in ["procrustes", "whitened", "affine", "random"]}
                mapas["barajada"] = fit_map(barajadas, filas_rec, "procrustes")
                if donante == receptor:
                    mapas = {"identidad": None}
                for tipo, mapa in mapas.items():
                    if mapa is None:
                        cosido = h_don_eval
                    else:
                        cosido = en_lotes(lambda h: apply_map(mapa, h, forma_rec), h_don_eval)
                    salida = {f: en_lotes(lambda h: rec.desde(h, capa)[f], cosido) for f in rec.factores}
                    fila = {"donante": donante, "receptor": receptor, "capa": capa, "mapa": tipo}
                    for f, logits in salida.items():
                        fila[f"acc_{f}"] = round((logits.argmax(1) == y_eval[:, FACTORES.index(f)]).float().mean().item(), 4)
                    filas.append(fila)
                print(receptor, capa, donante, {t: [v for k, v in fl.items() if k.startswith("acc")]
                                                for t, fl in zip(mapas, filas[-len(mapas):])}, flush=True)

    df = pd.DataFrame(filas)
    df.to_csv(ruta_salida(cfg, "resultados", args.salida), index=False)
    apuntar_tiempo(cfg, "E3b stitching", time.time() - t0)


if __name__ == "__main__":
    main()
