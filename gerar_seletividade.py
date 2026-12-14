import numpy as np
import matplotlib.pyplot as plt
from rb_gabor import extrair_caracteristicas

M = 128
y, x = np.indices((M, M))
grade = 0.5 + 0.5 * np.cos(2 * np.pi * y / 16)
rgb = np.stack([grade] * 3, axis=-1)

canais = [(1 / 16, 90.0), (1 / 16, 0.0)]
car = extrair_caracteristicas(rgb, canais, suavizacao=0)

centro = (slice(32, 96), slice(32, 96))
print(f"Canal correto (90°): {car[centro][..., 0].mean():.4f}")
print(f"Canal errado  (0°) : {car[centro][..., 3].mean():.4f}")

fig, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].imshow(grade, cmap="gray");          ax[0].set_title("(a) Entrada")
ax[1].imshow(car[..., 0], cmap="gray");    ax[1].set_title("(b) 90° (correto)")
ax[2].imshow(car[..., 3], cmap="gray");    ax[2].set_title("(c) 0° (errado)")
for a_ in ax: a_.axis("off")
plt.tight_layout()
plt.savefig("fig_seletividade.png", dpi=200)