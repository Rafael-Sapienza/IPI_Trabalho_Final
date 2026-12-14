import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from csa import detectar_canais
from rb_gabor import extrair_caracteristicas

nome = sys.argv[1]                      # ex.: mosaico1
img = np.array(Image.open(f"imagens/{nome}.png").convert("RGB"))
canais = detectar_canais(img / 255.0)   # csa.py espera float em [0, 1]
car = extrair_caracteristicas(img, canais)
print(f"{len(canais)} canais, tensor {car.shape}")

# Amplitude A1 de até 6 canais
n = min(6, len(canais))
fig, ax = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 3))
ax[0].imshow(img); ax[0].set_title("Imagem")
for i in range(n):
    F, phi = canais[i]
    ax[i + 1].imshow(car[:, :, 3 * i], cmap="gray")
    ax[i + 1].set_title(f"F={F:.3f}, φ={phi:.0f}°", fontsize=9)
for a_ in ax: a_.axis("off")
plt.tight_layout()
plt.savefig(f"fig_amp_{nome}.png", dpi=200)

# Três amplitudes do canal 0
fig, ax = plt.subplots(1, 3, figsize=(9, 3))
for k, t in enumerate(["(a) A1", "(b) A2", "(c) A3"]):
    ax[k].imshow(car[:, :, k], cmap="gray"); ax[k].set_title(t); ax[k].axis("off")
plt.tight_layout()
plt.savefig(f"fig_tres_amplitudes_{nome}.png", dpi=200)