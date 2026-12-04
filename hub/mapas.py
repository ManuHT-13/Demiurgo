import torch


class Pca:
    def __init__(self, x, k):
        self.media = x.mean(0)
        _, s, vt = torch.linalg.svd(x - self.media, full_matrices=False)
        self.base = vt[:k].T
        self.std = s[:k] / (len(x) - 1) ** 0.5

    def a_k(self, x):
        return (x - self.media) @ self.base

    def desde_k(self, c):
        return self.media + c @ self.base.T


def rango(x, tolerancia=1e-5):
    # componentes con varianza real; los canales muertos (p. ej. del autoencoder) darían divisiones por cero al blanquear
    s = torch.linalg.svdvals(x - x.mean(0))
    return int((s > tolerancia * s[0]).sum())


def procrustes(a, b):
    # rotación R (k x k) que minimiza ||a R - b||
    u, _, vt = torch.linalg.svd(a.T @ b)
    return u @ vt


def escala_global(a, b):
    return (torch.linalg.norm(b) / torch.linalg.norm(a)).item()


def rotacion_aleatoria(k, generador):
    q, r = torch.linalg.qr(torch.randn(k, k, generator=generador, device=generador.device))
    return q * torch.sign(torch.diagonal(r))


def ridge(a, b, alfa=1e-2):
    gram = a.T @ a
    lam = alfa * torch.trace(gram) / len(gram)
    return torch.linalg.solve(gram + lam * torch.eye(len(gram), device=a.device), a.T @ b)


def mlp(a, b, pasos=1500, semilla=0):
    torch.manual_seed(semilla)
    red = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 512), torch.nn.ReLU(),
                              torch.nn.Linear(512, b.shape[1])).to(a.device)
    escala_a, escala_b = a.std(), b.std()
    opt = torch.optim.Adam(red.parameters(), lr=1e-3)
    for _ in range(pasos):
        idx = torch.randint(len(a), (1024,), device=a.device)
        perdida = (red(a[idx] / escala_a) - b[idx] / escala_b).pow(2).mean()
        opt.zero_grad()
        perdida.backward()
        opt.step()
    red.eval()
    return lambda x: red(x / escala_a).detach() * escala_b


def ajustar(tipo, a, b, generador=None):
    # Devuelve una función que lleva coordenadas PCA de A a coordenadas PCA de B
    if tipo == "procrustes":
        r, s = procrustes(a, b), escala_global(a, b)
        return lambda x: s * x @ r
    if tipo == "blanqueada":
        sa, sb = a.std(0), b.std(0)
        r = procrustes(a / sa, b / sb)
        return lambda x: (x / sa) @ r * sb
    if tipo.startswith("blanqueo_"):
        # blanqueo parcial: cada componente se divide por std^beta (0 = procrustes, 1 = blanqueada)
        beta = float(tipo.split("_")[1])
        sa, sb = a.std(0) ** beta, b.std(0) ** beta
        r, s = procrustes(a / sa, b / sb), escala_global(a / sa, b / sb)
        return lambda x: s * (x / sa) @ r * sb
    if tipo == "ridge":
        w = ridge(a, b)
        return lambda x: x @ w
    if tipo == "mlp":
        return mlp(a, b)
    if tipo == "aleatoria":
        r, s = rotacion_aleatoria(a.shape[1], generador), escala_global(a, b)
        return lambda x: s * x @ r
    if tipo == "barajada":
        p = torch.randperm(len(b), generator=generador, device=generador.device)
        r, s = procrustes(a, b[p]), escala_global(a, b)
        return lambda x: s * x @ r
    raise ValueError(tipo)


def angulo_medio(r1, r2):
    # ángulo medio (grados) de la rotación que separa r1 de r2
    autovalores = torch.linalg.eigvals(r1.T @ r2)
    return torch.rad2deg(torch.angle(autovalores).abs()).mean().item()


def cka_lineal(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return ((x.T @ y).pow(2).sum() / (torch.linalg.norm(x.T @ x) * torch.linalg.norm(y.T @ y))).item()
