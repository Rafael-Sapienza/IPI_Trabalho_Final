import numpy as np
from rb_gabor import rgb_para_ihs, ihs_para_rb, drbft, idrbft

rng = np.random.default_rng(0)
img = rng.random((128, 128, 3))
I, H, S = rgb_para_ihs(img)
a, b = ihs_para_rb(I, H, S)

a2, b2 = idrbft(*drbft(a, b))
erro_ida_volta = max(np.abs(a - a2).max(), np.abs(b - b2).max())
erro_norma = np.abs(np.sqrt(np.abs(a)**2 + np.abs(b)**2) - I).max()

print(f"DRBFT -> IDRBFT: {erro_ida_volta:.2e}")
print(f"Norma do RB - I: {erro_norma:.2e}")