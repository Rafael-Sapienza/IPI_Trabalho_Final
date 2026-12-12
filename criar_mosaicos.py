"""
Cria mosaicos de texturas coloridas a partir de imagens do VisTex
(MIT Media Lab), a mesma base usada no artigo.

As texturas originais (512x512) ficam em imagens/vistex/.
Para cada mosaico também é salvo o mapa de verdade (ground truth),
em que cada região recebe um rótulo inteiro 0, 1, 2, ...
Esse mapa permite medir a acurácia da segmentação.

Fonte: https://vismod.media.mit.edu/pub/VisTex/Images/Reference/
"""

import numpy as np
from PIL import Image

PASTA = "imagens/vistex"


def carregar(nome, tamanho):
    """Lê uma textura e recorta um bloco central de tamanho x tamanho."""
    imagem = np.array(Image.open(f"{PASTA}/{nome}.png").convert("RGB"))
    altura, largura, _ = imagem.shape
    y0 = (altura - tamanho) // 2
    x0 = (largura - tamanho) // 2
    return imagem[y0:y0 + tamanho, x0:x0 + tamanho]


def mosaico_quadrantes(nomes, tamanho=512):
    """Quatro texturas, uma em cada quadrante (como a Fig. 2(a) do artigo)."""
    metade = tamanho // 2
    imagem = np.zeros((tamanho, tamanho, 3), dtype=np.uint8)
    verdade = np.zeros((tamanho, tamanho), dtype=np.uint8)

    for rotulo, nome in enumerate(nomes):
        y0 = 0 if rotulo < 2 else metade
        x0 = 0 if rotulo % 2 == 0 else metade
        imagem[y0:y0 + metade, x0:x0 + metade] = carregar(nome, tamanho)[
            y0:y0 + metade, x0:x0 + metade
        ]
        verdade[y0:y0 + metade, x0:x0 + metade] = rotulo

    return imagem, verdade


def mosaico_circulo(nomes_quadrantes, nome_circulo, tamanho=512, raio=None):
    """Quatro quadrantes e um círculo central (como a Fig. 2(c) do artigo)."""
    imagem, verdade = mosaico_quadrantes(nomes_quadrantes, tamanho)

    if raio is None:
        raio = tamanho // 4

    y, x = np.indices((tamanho, tamanho))
    centro = tamanho / 2
    dentro = (y - centro) ** 2 + (x - centro) ** 2 <= raio ** 2

    imagem[dentro] = carregar(nome_circulo, tamanho)[dentro]
    verdade[dentro] = len(nomes_quadrantes)

    return imagem, verdade


def salvar(nome, imagem, verdade):
    Image.fromarray(imagem).save(f"imagens/{nome}.png")
    # Rótulos multiplicados para o mapa ficar visível ao abrir o arquivo;
    # use carregar_verdade() para recuperar os rótulos 0, 1, 2, ...
    Image.fromarray((verdade * 50).astype(np.uint8)).save(
        f"imagens/{nome}_gt.png"
    )
    print(f"imagens/{nome}.png e imagens/{nome}_gt.png salvos")


def carregar_verdade(caminho):
    """Lê um mapa *_gt.png e devolve os rótulos 0, 1, 2, ..."""
    return (np.array(Image.open(caminho)) // 50).astype(int)


if __name__ == "__main__":
    # Mosaico 1: palha, pelo, folhas, água (parecido com a Fig. 2(a)).
    imagem, verdade = mosaico_quadrantes(
        ["Fabric.0000", "Fabric.0004", "Leaves.0010", "Water.0005"]
    )
    salvar("mosaico1", imagem, verdade)

    # Mosaico 2: quatro quadrantes + círculo (parecido com a Fig. 2(c)).
    imagem, verdade = mosaico_circulo(
        ["Leaves.0010", "Tile.0007", "Fabric.0004", "Food.0000"],
        "Fabric.0017"
    )
    salvar("mosaico2", imagem, verdade)
