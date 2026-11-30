import time, torch, numpy as np
from comun import Autoencoder, a_tensor

dev = 'cuda'
imgs = np.random.randint(0, 255, (100000, 64, 64, 3), dtype=np.uint8)
m = Autoencoder(32).to(dev)
opt = torch.optim.AdamW(m.parameters())
sync = torch.cuda.synchronize

for k in range(25):
    idx = np.random.permutation(100000)[:1024]
    sync(); t0 = time.time()
    x = a_tensor(imgs[idx], dev); sync(); t1 = time.time()
    loss = ((m(x) - x) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sync(); t2 = time.time()
    if k >= 5:
        print(f'datos {t1-t0:.3f}s | modelo {t2-t1:.3f}s')