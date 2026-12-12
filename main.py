"""
Segmentação de texturas coloridas com filtros Quatérnio-Gabor.

Uso:
    python main.py                          # usa imagens/mosaico1.png
    python main.py imagens/mosaico2.png
    python main.py imagens/mosaico2.png 6   # K do k-means = 6

As figuras também são salvas em resultados/.
Se existir um mapa de verdade <nome>_gt.png, a acurácia é exibida.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from csa import detectar_canais
from rb_gabor import extrair_caracteristicas
from segmentation import segmentar


CAMINHO = sys.argv[1] if len(sys.argv) > 1 else "imagens/mosaico1.png"
N_CLUSTERS = int(sys.argv[2]) if len(sys.argv) > 2 else 6

NOME = os.path.splitext(os.path.basename(CAMINHO))[0]
os.makedirs("resultados", exist_ok=True)


def visualizar_caracteristicas(caracteristicas, canais, maximo=12):
    """Mostra a amplitude RB completa (1ª das 3 amplitudes) de cada canal."""

    quantidade = min(len(canais), maximo)
    colunas = (quantidade + 1) // 2

    fig, axes = plt.subplots(2, colunas, figsize=(3 * colunas, 6.5))
    axes = np.array(axes).flatten()

    for i in range(quantidade):
        frequencia, angulo = canais[i]
        axes[i].imshow(caracteristicas[:, :, 3 * i], cmap="gray")
        axes[i].set_title(f"f={frequencia:.3f}, θ={angulo:.0f}°", fontsize=9)
        axes[i].axis("off")

    for i in range(quantidade, len(axes)):
        axes[i].axis("off")

    fig.suptitle("Amplitude RB de cada canal Gabor")
    plt.tight_layout()
    plt.savefig(f"resultados/{NOME}_caracteristicas.png", dpi=100)


def acuracia(mapa, verdade):
    """
    Cada região encontrada é associada à textura verdadeira que mais
    aparece nela; a acurácia é a fração de pixels corretos.
    """
    previsto = np.zeros_like(verdade)
    for r in np.unique(mapa):
        regiao = mapa == r
        previsto[regiao] = np.bincount(verdade[regiao]).argmax()
    return float(np.mean(previsto == verdade))


# 1. Carrega a imagem
imagem = np.array(Image.open(CAMINHO).convert("RGB"))
print("Imagem:", CAMINHO, imagem.shape)

# 2. Detecta os canais espectrais (CSA)
canais = detectar_canais(imagem)

print(f"\n{len(canais)} canais encontrados (frequência em ciclos/pixel):")
for frequencia, angulo in canais:
    print(f"  f = {frequencia:.4f} (período {1 / frequencia:5.1f} px), "
          f"θ = {angulo:5.1f}°")

# 3. Extrai as características RB-Gabor
caracteristicas = extrair_caracteristicas(imagem, canais)

print("\nFormato das características:", caracteristicas.shape)

visualizar_caracteristicas(caracteristicas, canais)

# 4. Executa a segmentação
saida = segmentar(
    caracteristicas,
    imagem,
    n_componentes=5,
    n_clusters=N_CLUSTERS,
    tamanho_janela=7
)

# 5. Avaliação (somente se houver mapa de verdade)
caminho_gt = os.path.splitext(CAMINHO)[0] + "_gt.png"
if os.path.exists(caminho_gt):
    from criar_mosaicos import carregar_verdade
    verdade = carregar_verdade(caminho_gt)
    print("\nAcurácia:")
    for etapa in ["kmeans", "mean_shift", "final"]:
        print(f"  {etapa:10s}: {100 * acuracia(saida[etapa], verdade):.1f}%")

# 6. Exibe o resultado
fig, axes = plt.subplots(1, 4, figsize=(18, 5))

axes[0].imshow(imagem)
axes[0].set_title("Imagem original")

axes[1].imshow(saida["kmeans"], cmap="tab10", interpolation="nearest")
axes[1].set_title(f"k-means (K = {N_CLUSTERS})")

axes[2].imshow(saida["mean_shift"], cmap="tab10", interpolation="nearest")
axes[2].set_title("Após mean shift")

axes[3].imshow(saida["resultado"])
axes[3].set_title("Segmentação final")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(f"resultados/{NOME}_etapas.png", dpi=100)
Image.fromarray(saida["resultado"]).save(f"resultados/{NOME}_segmentacao.png")
print(f"\nFiguras salvas em resultados/{NOME}_*.png")

plt.show()
