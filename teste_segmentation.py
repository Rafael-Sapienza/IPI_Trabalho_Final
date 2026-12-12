
import numpy as np
import matplotlib.pyplot as plt

from segmentation import segmentar


def criar_mosaico(tamanho=256):

    imagem = np.zeros(
        (tamanho, tamanho, 3),
        dtype=np.float64
    )

    metade = tamanho // 2

    y, x = np.indices((metade, metade))

    # Região 1: listras horizontais
    textura1 = (
        0.5 + 0.5 * np.cos(2 * np.pi * y / 16)
    )

    # Região 2: listras verticais
    textura2 = (
        0.5 + 0.5 * np.cos(2 * np.pi * x / 16)
    )

    # Região 3: listras diagonais
    textura3 = (
        0.5 + 0.5 * np.cos(
            2 * np.pi * (x + y) / 16
        )
    )

    # Região 4: padrão xadrez
    textura4 = (
        ((x // 8 + y // 8) % 2)
    ).astype(float)

    # Converte cada textura para RGB
    for i, textura in enumerate([
        textura1,
        textura2,
        textura3,
        textura4
    ]):

        inicio_y = 0 if i < 2 else metade
        inicio_x = 0 if i % 2 == 0 else metade

        imagem[
            inicio_y:inicio_y + metade,
            inicio_x:inicio_x + metade
        ] = np.stack(
            [textura] * 3,
            axis=-1
        )

    return (imagem * 255).astype(np.uint8)


# Cria a imagem
imagem = criar_mosaico()

# Simula o tensor de características.
# Na integração real, substitua esta linha pelo
# resultado de extrair_caracteristicas() do Integrante 2.

rng = np.random.default_rng(42)

M, N, _ = imagem.shape

# Apenas para testar a interface do módulo:
# cria um tensor artificial com 12 características.

def criar_caracteristicas_simuladas(M, N):

    caracteristicas = np.zeros((M, N, 12))

    metade_m = M // 2
    metade_n = N // 2

    regioes = [
        (slice(0, metade_m), slice(0, metade_n)),
        (slice(0, metade_m), slice(metade_n, N)),
        (slice(metade_m, M), slice(0, metade_n)),
        (slice(metade_m, M), slice(metade_n, N))
    ]

    rng = np.random.default_rng(42)

    for i, regiao in enumerate(regioes):

        # Cada região recebe uma assinatura própria.
        caracteristicas[regiao[0], regiao[1], i] = 5.0

        # Pequeno ruído para evitar dados completamente constantes.
        ruido = rng.normal(
            0,
            0.05,
            size=caracteristicas[regiao[0], regiao[1]].shape
        )

        caracteristicas[regiao[0], regiao[1]] += ruido

    return caracteristicas

# Executa a segmentação
caracteristicas = criar_caracteristicas_simuladas(M, N)

resultado = segmentar(
    caracteristicas,
    imagem,
    n_componentes=4,
    n_clusters=6
)["resultado"]

# Visualização
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(imagem)
plt.title("Imagem original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(resultado)
plt.title("Imagem segmentada")
plt.axis("off")

plt.tight_layout()
plt.show()
