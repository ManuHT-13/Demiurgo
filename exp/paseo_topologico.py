"""
paseo_topologico.py

Paseos por el manifold latente de un autoencoder de 3D Shapes.

Modos comparados sobre los mismos pares (inicio, objetivo):
  lineal        recta euclidea
  dijkstra      camino minimo sobre el grafo kNN, suavizado, proyectado y
                reparametrizado por longitud de arco
  tpf           flujo guiado por potencial armonico + atraccion + repulsion,
                con proyeccion mean-shift
  tpf_alpha0    tpf sin termino armonico (ablacion)

Requiere: numpy, scipy, torch y el modulo comun.
"""

import argparse
import copy
import json
import os

import numpy as np
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from comun import N_VALORES, Autoencoder, a_tensor, cargar_indices, guardar_rejilla


def parsear():
    p = argparse.ArgumentParser()
    p.add_argument('--ruta', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--n-recorridos', type=int, default=20)
    p.add_argument('--pasos', type=int, default=25)
    p.add_argument('--m-latentes', type=int, default=20000)
    p.add_argument('--k-vecinos', type=int, default=15)
    p.add_argument('--umbral-densidad-pct', type=float, default=5.0)
    p.add_argument('--alpha-armonico', type=float, default=1.0)
    p.add_argument('--beta-atractor', type=float, default=1.0)
    p.add_argument('--gamma-repulsor', type=float, default=0.5)
    p.add_argument('--tamano-paso', type=float, default=1.0)
    p.add_argument('--paso-proyeccion', type=float, default=0.3)
    p.add_argument('--suavizado', type=int, default=3)
    p.add_argument('--salida', default='salida_topologica')
    p.add_argument('--semilla', type=int, default=0)
    p.add_argument('--dispositivo',
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def pesos_relativos(dist, sigma):
    dist = np.atleast_1d(dist)
    w = np.exp(-0.5 * ((dist - dist[0]) / sigma) ** 2)
    return w / (w.sum() + 1e-12)


class CampoArmonico:
    def __init__(self, grafo, nodos, U):
        self.grafo = grafo
        self.Z = grafo.Zp[nodos]
        self.U = U
        self.arbol = cKDTree(self.Z)
        self.k = min(2 * grafo.k, len(nodos))

    def gradiente(self, z):
        sigma = self.grafo.sigma
        dist, i = self.arbol.query(z, k=self.k)
        dist, i = np.atleast_1d(dist), np.atleast_1d(i)
        w = pesos_relativos(dist, sigma)
        X, u = self.Z[i], self.U[i]
        Xc = X - w @ X
        uc = u - w @ u
        sw = np.sqrt(w)
        Xw = Xc * sw[:, None]
        uw = uc * sw
        lam = 1e-2 * sigma ** 2
        A = Xw @ Xw.T + lam * np.eye(len(w))
        return Xw.T @ np.linalg.solve(A, uw)


class GrafoVariedad:
    def __init__(self, Z, k, umbral_pct):
        self.Z = np.ascontiguousarray(Z, dtype=np.float64)
        self.N, self.d = self.Z.shape
        self.k = k
        self.arbol = cKDTree(self.Z)
        dist, idx = self.arbol.query(self.Z, k=k + 1)
        dist, idx = dist[:, 1:], idx[:, 1:]

        self.densidad = 1.0 / (dist.mean(axis=1) + 1e-12)
        self.umbral = float(np.percentile(self.densidad, umbral_pct))
        permitido = self.densidad >= self.umbral
        self.sigma = float(np.median(dist.mean(axis=1)))

        self.perm = np.where(permitido)[0]
        self.proh = np.where(~permitido)[0]
        self.n_perm = len(self.perm)
        self.Zp = self.Z[self.perm]
        self.Zf = self.Z[self.proh] if len(self.proh) else None
        self.arbol_p = cKDTree(self.Zp)
        self.arbol_f = cKDTree(self.Zf) if self.Zf is not None else None

        mapa = -np.ones(self.N, dtype=np.int64)
        mapa[self.perm] = np.arange(self.n_perm)
        filas = np.repeat(np.arange(self.N), k)
        cols = idx.ravel()
        d = dist.ravel()
        ok = permitido[filas] & permitido[cols]
        f, c, d = mapa[filas[ok]], mapa[cols[ok]], d[ok]

        n = self.n_perm
        W = coo_matrix((1.0 / (1.0 + (d / self.sigma) ** 2), (f, c)), shape=(n, n)).tocsr()
        G = coo_matrix((d, (f, c)), shape=(n, n)).tocsr()
        self.W = W.maximum(W.T).tocsr()
        self.G = G.maximum(G.T).tocsr()
        self.L = (diags(np.asarray(self.W.sum(axis=1)).ravel()) - self.W).tocsr()
        self.n_comp, self.etq = connected_components(self.W, directed=False)

    def snap(self, z):
        _, i = self.arbol_p.query(z, k=1)
        return int(i)

    def campo_armonico(self, i_s, i_t):
        if i_s == i_t or self.etq[i_s] != self.etq[i_t]:
            return None
        nodos = np.where(self.etq == self.etq[i_s])[0]
        pos = -np.ones(self.n_perm, dtype=np.int64)
        pos[nodos] = np.arange(len(nodos))
        a, b = pos[i_s], pos[i_t]
        Lc = self.L[nodos][:, nodos].tocsr()
        U = np.zeros(len(nodos))
        U[a] = 1.0
        libres = np.setdiff1d(np.arange(len(nodos)), [a, b])
        if len(libres):
            Lff = Lc[libres][:, libres].tocsc()
            rhs = -Lc[libres][:, [a]].toarray().ravel()
            U[libres] = spsolve(Lff, rhs)
        return CampoArmonico(self, nodos, U)

    def repulsor(self, z):
        if self.arbol_f is None:
            return np.zeros_like(z)
        k = min(10, len(self.Zf))
        dist, i = self.arbol_f.query(z, k=k)
        i = np.atleast_1d(i)
        r = z - self.Zf[i]
        n = np.linalg.norm(r, axis=1) + 1e-12
        w = np.exp(-(n / (2 * self.sigma)) ** 2)
        v = (w[:, None] * r / n[:, None]).sum(axis=0)
        nv = np.linalg.norm(v)
        return v / nv * min(nv, 1.0) if nv > 1e-12 else v

    def proyectar(self, z, paso):
        k = min(2 * self.k, self.n_perm)
        dist, i = self.arbol_p.query(z, k=k)
        dist, i = np.atleast_1d(dist), np.atleast_1d(i)
        w = pesos_relativos(dist, self.sigma)
        return z + paso * (w @ self.Zp[i] - z)

    def geodesica(self, z_s, z_t):
        i_s, i_t = self.snap(z_s), self.snap(z_t)
        dist, pred = dijkstra(self.G, directed=False, indices=i_s,
                              return_predecessors=True)
        if not np.isfinite(dist[i_t]):
            return None, np.nan
        camino = [i_t]
        while camino[-1] != i_s:
            camino.append(int(pred[camino[-1]]))
        camino = camino[::-1]
        ref = (dist[i_t] + np.linalg.norm(z_s - self.Zp[i_s])
               + np.linalg.norm(z_t - self.Zp[i_t]))
        poly = np.vstack([z_s, self.Zp[camino], z_t])
        return poly, float(ref)


def remuestrear(poly, n):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return np.repeat(poly[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, j]) for j in range(poly.shape[1])], axis=1)


def suavizar(poly, it):
    p = poly.copy()
    for _ in range(it):
        if len(p) < 3:
            break
        q = p.copy()
        q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        p = q
    return p


def trayectoria_lineal(grafo, z_s, z_t, a):
    t = np.linspace(0, 1, a.pasos)[:, None]
    return (1 - t) * z_s + t * z_t, False


def trayectoria_dijkstra(grafo, z_s, z_t, a):
    poly, _ = grafo.geodesica(z_s, z_t)
    if poly is None:
        return trayectoria_lineal(grafo, z_s, z_t, a)[0], True
    tray = remuestrear(suavizar(poly, a.suavizado), a.pasos)
    for j in range(1, a.pasos - 1):
        tray[j] = grafo.proyectar(tray[j], a.paso_proyeccion)
    tray = remuestrear(tray, a.pasos)
    tray[0], tray[-1] = z_s, z_t
    return tray, False


def trayectoria_tpf(grafo, z_s, z_t, a):
    campo = None
    if a.alpha_armonico > 0:
        campo = grafo.campo_armonico(grafo.snap(z_s), grafo.snap(z_t))
        if campo is None:
            return trayectoria_lineal(grafo, z_s, z_t, a)[0], True

    h = a.tamano_paso * np.linalg.norm(z_t - z_s) / a.pasos
    z = z_s.copy()
    tray = [z.copy()]
    llegado = False
    for _ in range(4 * a.pasos):
        v = np.zeros_like(z)
        if campo is not None:
            g = campo.gradiente(z)
            ng = np.linalg.norm(g)
            if ng > 1e-12:
                v += a.alpha_armonico * (-g / ng)
        u = z_t - z
        v += a.beta_atractor * u / (np.linalg.norm(u) + 1e-12)
        v += a.gamma_repulsor * grafo.repulsor(z)
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            break
        z = grafo.proyectar(z + h * v / nv, a.paso_proyeccion)
        tray.append(z.copy())
        if np.linalg.norm(z - z_t) < h:
            llegado = True
            break
    tray.append(z_t.copy())
    tray = remuestrear(np.stack(tray), a.pasos)
    tray[0], tray[-1] = z_s, z_t
    return tray, not llegado


def codificar(encoder, imgs, dispositivo, batch=512):
    zs = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            zs.append(encoder(a_tensor(imgs[i:i + batch], dispositivo)).cpu())
    return torch.cat(zs).numpy()


def decodificar(decoder, Z, dispositivo, batch=512):
    salidas = []
    with torch.no_grad():
        for i in range(0, len(Z), batch):
            z = torch.from_numpy(np.asarray(Z[i:i + batch])).float().to(dispositivo)
            salidas.append(decoder(z).cpu())
    return torch.cat(salidas)


def diagnosticar(grafo, Z_all, refs, fallbacks, ciclo):
    n, p, d = Z_all.shape
    pasos = np.linalg.norm(np.diff(Z_all, axis=1), axis=2)
    longitud = pasos.sum(axis=1)
    directa = np.linalg.norm(Z_all[:, -1] - Z_all[:, 0], axis=1)
    cv = pasos.std(axis=1) / (pasos.mean(axis=1) + 1e-12)

    plano = Z_all.reshape(-1, d)
    dn, _ = grafo.arbol.query(plano, k=1)
    dn = (dn / grafo.sigma).reshape(n, p)[:, 1:-1]
    err = (np.linalg.norm(ciclo(plano) - plano, axis=1) / grafo.sigma).reshape(n, p)[:, 1:-1]

    ok = np.isfinite(refs)
    rg = longitud[ok] / (refs[ok] + 1e-12) if ok.any() else np.array([np.nan])
    return {
        'ratio_directa_media': float((longitud / (directa + 1e-12)).mean()),
        'ratio_geodesica_media': float(np.nanmean(rg)),
        'ratio_geodesica_mediana': float(np.nanmedian(rg)),
        'cv_paso_media': float(cv.mean()),
        'dist_al_dato_sigma_media': float(dn.mean()),
        'dist_al_dato_sigma_p95': float(np.percentile(dn, 95)),
        'error_ciclo_sigma_medio': float(err.mean()),
        'fallbacks': int(np.sum(fallbacks)),
        'n_recorridos': int(n),
    }


def main():
    a = parsear()
    os.makedirs(a.salida, exist_ok=True)
    rng = np.random.default_rng(a.semilla)
    dev = a.dispositivo

    ckpt = torch.load(a.checkpoint, map_location=dev)
    modelo = Autoencoder(ckpt['dim_latente']).to(dev)
    modelo.load_state_dict(ckpt['estado'])
    modelo.eval()

    total = int(np.prod(N_VALORES))
    idx_m = rng.choice(total, size=a.m_latentes, replace=False)
    Z_m = codificar(modelo.encoder, cargar_indices(a.ruta, idx_m), dev)
    grafo = GrafoVariedad(Z_m, a.k_vecinos, a.umbral_densidad_pct)
    print(f'nodos permitidos {grafo.n_perm}/{grafo.N} | componentes {grafo.n_comp} | '
          f'sigma {grafo.sigma:.4f}')

    idx_pares = rng.choice(total, size=(a.n_recorridos, 2), replace=False)
    imgs = cargar_indices(a.ruta, idx_pares.reshape(-1))
    Z_pares = codificar(modelo.encoder, imgs, dev).astype(np.float64).reshape(
        a.n_recorridos, 2, -1)

    refs = np.array([grafo.geodesica(p[0], p[1])[1] for p in Z_pares])

    a0 = copy.copy(a)
    a0.alpha_armonico = 0.0
    modos = {
        'dijkstra': (trayectoria_dijkstra, a)
        #'tpf': (trayectoria_tpf, a),
        #'tpf_alpha0': (trayectoria_tpf, a0),
    }

    def ciclo(Z):
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), 512):
                z = torch.from_numpy(Z[i:i + 512]).float().to(dev)
                out.append(modelo.encoder(modelo.decoder(z)).cpu())
        return torch.cat(out).numpy().astype(np.float64)

    resultados = {}
    latentes = {}
    for nombre, (fn, args_m) in modos.items():
        trays, fb = [], []
        for r in range(a.n_recorridos):
            t, f = fn(grafo, Z_pares[r, 0], Z_pares[r, 1], args_m)
            trays.append(t)
            fb.append(f)
        Z_all = np.stack(trays)
        resultados[nombre] = diagnosticar(grafo, Z_all, refs, fb, ciclo)
        latentes[nombre] = Z_all.astype(np.float32)

        k = min(8, a.n_recorridos)
        d = Z_all.shape[2]
        dec = decodificar(modelo.decoder, Z_all[:k].reshape(-1, d), dev)
        dec = dec.reshape(k, a.pasos, 3, 64, 64)
        guardar_rejilla(dec, os.path.join(a.salida, f'paseo_{nombre}.png'))
        print(f'{nombre:11s} geod {resultados[nombre]["ratio_geodesica_media"]:.3f} | '
              f'dato/sigma {resultados[nombre]["dist_al_dato_sigma_media"]:.2f} | '
              f'ciclo/sigma {resultados[nombre]["error_ciclo_sigma_medio"]:.2f} | '
              f'fallbacks {resultados[nombre]["fallbacks"]}')

    np.savez(os.path.join(a.salida, 'latentes.npz'), **latentes)
    info = {
        'grafo': {'n_perm': grafo.n_perm, 'n': grafo.N, 'componentes': int(grafo.n_comp),
                  'sigma': grafo.sigma},
        'pares_desconectados': int(np.sum(~np.isfinite(refs))),
        'modos': resultados,
        'args': vars(a),
    }
    with open(os.path.join(a.salida, 'metricas.json'), 'w') as f:
        json.dump(info, f, indent=2)


if __name__ == '__main__':
    main()
