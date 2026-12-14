"""
teste_rb_gabor.py — Teste isolado do módulo rb_gabor.py (Integrante 2).

Valida:
1. Conversão RGB -> I-H-S (intervalos e pixels acromáticos).
2. Representação RB e invertibilidade exata de DRBFT / IDRBFT.
3. Resposta em frequência do filtro Daisy Petal Gabor.
4. Extração do tensor (M, N, 3 * num_canais) com canais fixos (F, theta),
   tanto em imagem sintética quanto em imagens/mosaico1.png.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from rb_gabor import (
    rgb_para_ihs,
    ihs_para_rb,
    drbft,
    idrbft,
    criar_filtro_gabor,
    extrair_caracteristicas,
)


def testar_funcoes_base():
    # 1. Teste RGB -> IHS
    rgb_teste = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]],
        dtype=np.uint8,
    )
    I, H, S = rgb_para_ihs(rgb_teste)
    assert I.shape == H.shape == S.shape == (1, 4)
    assert np.all((I >= 0.0) & (I <= 1.0))
    assert np.all((H >= 0.0) & (H < 2 * np.pi))
    assert np.all((S >= 0.0) & (S <= 1.0))
    assert np.isclose(S[0, 3], 0.0) and np.isclose(H[0, 3], 0.0), "Pixel cinza deve ter S=0 e H=0"

    # 2. Teste IHS -> RB e invertibilidade DRBFT / IDRBFT
    rng = np.random.default_rng(42)
    img_rand = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    I, H, S = rgb_para_ihs(img_rand)
    a, b = ihs_para_rb(I, H, S)
    Fa, Fb = drbft(a, b)
    a_rec, b_rec = idrbft(Fa, Fb)
    assert np.allclose(a, a_rec, atol=1e-10) and np.allclose(b, b_rec, atol=1e-10), (
        "Falha na reconstrução IDRBFT(DRBFT(q))"
    )

    # 3. Teste do filtro Daisy Petal Gabor (pico deve ser 1.0 em (F, theta))
    H_filtro = criar_filtro_gabor((128, 128), frequencia=0.125, angulo=0.0)
    assert H_filtro.shape == (128, 128)
    assert np.isclose(H_filtro.max(), 1.0, atol=1e-6), (
        f"Pico do filtro deveria ser ~1.0, mas deu {H_filtro.max()} (verifique criar_filtro_gabor)"
    )

    print("[OK] Testes matemáticos base (IHS, RB, DRBFT/IDRBFT, Filtro Gabor) passaram!")


def criar_mosaico_sintetico(tamanho=256):
    imagem = np.zeros((tamanho, tamanho, 3), dtype=np.float64)
    metade = tamanho // 2
    y, x = np.indices((metade, metade))

    # Q0 (sup. esq.): listras horizontais vermelhas/amarelas -> F = 1/16 = 0.0625, 90°
    p0 = 0.5 + 0.5 * np.cos(2 * np.pi * y / 16.0)
    imagem[:metade, :metade] = np.stack([np.ones_like(p0), p0, 0.1 * np.ones_like(p0)], axis=-1)

    # Q1 (sup. dir.): listras verticais verdes/cianas -> F = 1/16 = 0.0625, 0°
    p1 = 0.5 + 0.5 * np.cos(2 * np.pi * x / 16.0)
    imagem[:metade, metade:] = np.stack([0.1 * np.ones_like(p1), np.ones_like(p1), p1], axis=-1)

    # Q2 (inf. esq.): mesma frequência/ângulo de Q1, mas cor diferente (azul/magenta)
    imagem[metade:, :metade] = np.stack([p1, 0.1 * np.ones_like(p1), np.ones_like(p1)], axis=-1)

    # Q3 (inf. dir.): listras diagonais de alta frequência -> F = sqrt(2)/8 ≈ 0.1768, 45°
    p3 = 0.5 + 0.5 * np.cos(2 * np.pi * (x + y) / 8.0)
    imagem[metade:, metade:] = np.stack([p3, 0.8 * p3, 0.2 * np.ones_like(p3)], axis=-1)

    return (imagem * 255).astype(np.uint8)


if __name__ == "__main__":
    testar_funcoes_base()

    # Usa imagens/mosaico1.png se existir; caso contrário, gera o mosaico sintético
    caminho_mosaico = "imagens/mosaico1.png"
    if os.path.exists(caminho_mosaico):
        imagem = np.array(Image.open(caminho_mosaico).convert("RGB"))
        titulo = caminho_mosaico
    else:
        imagem = criar_mosaico_sintetico(256)
        titulo = "Mosaico sintético"

    # Canais fixos (frequencia, angulo_em_graus) simulando a saída do Integrante 1
    canais_fixos = [
        (0.0625, 0.0),
        (0.0625, 90.0),
        (0.1768, 45.0),
    ]

    caracteristicas = extrair_caracteristicas(imagem, canais_fixos)

    M, N, _ = imagem.shape
    esperado = (M, N, 3 * len(canais_fixos))
    assert caracteristicas.shape == esperado, f"Shape esperado {esperado}, obtido {caracteristicas.shape}"
    assert np.all(np.isfinite(caracteristicas)), "Existem valores NaN ou Inf no tensor!"
    assert caracteristicas.max() > 0, "Tensor zerado!"

    print(f"[OK] Imagem testada: {titulo} {imagem.shape}")
    print(f"[OK] Tensor de saída: {caracteristicas.shape} (3 amplitudes x {len(canais_fixos)} canais)")
    print(f"     Min: {caracteristicas.min():.4f} | Max: {caracteristicas.max():.4f}")

    # Visualiza as 3 amplitudes (|q|, |a|, |b|) extraídas para cada canal
    n = len(canais_fixos)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.3 * n))
    for i, (f, ang) in enumerate(canais_fixos):
        axes[i, 0].imshow(imagem)
        axes[i, 0].set_title(f"Original (Canal {i+1})")

        nomes = [
            f"|q| completa (f={f:.3f}, θ={ang:.0f}°)",
            "|a| (1ª parte complexa)",
            "|b| (2ª parte complexa)",
        ]
        for j in range(3):
            axes[i, j + 1].imshow(caracteristicas[:, :, 3 * i + j], cmap="viridis")
            axes[i, j + 1].set_title(nomes[j])

        for j in range(4):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.show()