"""
Etapas não supervisionadas do artigo (seção 4):

    PCA -> k-means -> suavização por mean shift -> limiarização
    -> pós-processamento -> bordas sobrepostas à imagem original
"""

import numpy as np

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth
from scipy.ndimage import uniform_filter, label as rotular_componentes
from scipy.ndimage import binary_dilation, zoom


# ----------------------------------------------------------------------
# 1. PCA
# ----------------------------------------------------------------------

def reduzir_dimensionalidade(caracteristicas, n_componentes=5):
    """
    Reduz a dimensionalidade do tensor de características
    utilizando PCA.

    Parameters
    ----------
    caracteristicas : ndarray
        Tensor (M, N, C).

    n_componentes : int
        Número de dimensões desejadas (4, 5 ou 6, como no artigo).

    Returns
    -------
    ndarray
        Matriz reduzida (M*N, n_componentes).
    """

    if caracteristicas.ndim != 3:
        raise ValueError("O tensor deve possuir formato (M, N, C).")

    M, N, C = caracteristicas.shape

    if not 4 <= n_componentes <= 6:
        raise ValueError("O PCA deve utilizar 4, 5 ou 6 componentes.")

    if n_componentes > min(M * N, C):
        raise ValueError(
            f"Número de componentes ({n_componentes}) maior que o "
            f"número de características ({C}). Detecte mais canais."
        )

    X = caracteristicas.reshape(M * N, C)

    if not np.all(np.isfinite(X)):
        raise ValueError("As características possuem valores inválidos.")

    # Padronização das características, para evitar que canais com
    # amplitudes maiores dominem a análise.
    X_normalizado = StandardScaler().fit_transform(X)

    pca = PCA(n_components=n_componentes)

    Z = pca.fit_transform(X_normalizado)

    print("Variância explicada por componente:",
          np.round(pca.explained_variance_ratio_, 3))
    print("Variância acumulada:",
          round(float(pca.explained_variance_ratio_.sum()), 3))

    return Z


# ----------------------------------------------------------------------
# 2. k-means
# ----------------------------------------------------------------------

def aplicar_kmeans(
    dados,
    n_clusters=6,
    random_state=42,
    max_amostras=30000
):
    """
    Aplica K-means aos vetores de características ("textons").

    O artigo recomenda K maior que o número de regiões; grupos que
    representam a mesma textura são unidos depois, no mean shift.

    Para acelerar, o modelo é ajustado numa amostra aleatória de
    pixels e depois aplicado a todos.

    Returns
    -------
    labels : ndarray (M*N,)
    centroides : ndarray (K, D)
    """

    if n_clusters < 2:
        raise ValueError("K deve ser pelo menos 2.")

    if n_clusters > len(dados):
        raise ValueError("K não pode superar o número de amostras.")

    rng = np.random.default_rng(random_state)
    quantidade = min(max_amostras, len(dados))
    amostra = dados[rng.choice(len(dados), quantidade, replace=False)]

    modelo = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=random_state
    )

    modelo.fit(amostra)

    labels = modelo.predict(dados)

    return labels, modelo.cluster_centers_


# ----------------------------------------------------------------------
# 3. Mean shift
# ----------------------------------------------------------------------

def filtrar_mean_shift(
    mapa,
    raio_espacial=8,
    banda=1.0,
    max_iter=10,
    passo=2,
    tolerancia=1e-3
):
    """
    Filtragem mean shift no domínio conjunto espaço-características
    (Comaniciu e Meer, 2002, seção 4).

    Para cada pixel, o vetor y é deslocado iterativamente para a média
    ponderada dos vetores dos vizinhos dentro de uma janela espacial de
    raio `raio_espacial`, com peso gaussiano exp(-||z - y||^2 / 2h^2)
    no espaço de características (h = `banda`). Vizinhos de outra
    textura (longe no espaço de características) quase não pesam, então
    a região é suavizada sem borrar as fronteiras entre texturas.

    Simplificação: a janela espacial fica centrada no pixel original
    (só o vetor de características se desloca), o que permite uma
    implementação vetorizada em NumPy.

    Parameters
    ----------
    mapa : ndarray (M, N, D)
    raio_espacial : int
    banda : float
    max_iter : int
    passo : int
        Espaçamento entre os vizinhos usados na janela (1 = todos).
    tolerancia : float
        Para quando o deslocamento médio fica abaixo desse valor.

    Returns
    -------
    ndarray (M, N, D) com os vetores filtrados (modos locais).
    """

    M, N, D = mapa.shape

    dados = mapa.astype(np.float32)
    r = int(raio_espacial)

    preenchido = np.pad(dados, ((r, r), (r, r), (0, 0)), mode="reflect")

    deslocamentos = [
        (dy, dx)
        for dy in range(-r, r + 1, passo)
        for dx in range(-r, r + 1, passo)
        if dy * dy + dx * dx <= r * r
    ]

    y = dados.copy()
    fator = -1.0 / (2.0 * banda**2)

    for iteracao in range(max_iter):

        numerador = np.zeros_like(y)
        denominador = np.zeros((M, N, 1), dtype=np.float32)

        for dy, dx in deslocamentos:
            vizinhos = preenchido[r + dy:r + dy + M, r + dx:r + dx + N]
            distancia = np.sum((vizinhos - y) ** 2, axis=2, keepdims=True)
            peso = np.exp(fator * distancia)
            numerador += peso * vizinhos
            denominador += peso

        novo_y = numerador / denominador
        movimento = float(np.mean(np.linalg.norm(novo_y - y, axis=2)))
        y = novo_y

        if movimento < tolerancia * banda:
            break

    print(f"Mean shift: {iteracao + 1} iterações, "
          f"deslocamento final médio {movimento:.4f}")

    return y


def agrupar_modos(
    dados_filtrados,
    centroides_kmeans,
    banda,
    max_amostras=10000,
    random_state=42
):
    """
    Agrupa os vetores filtrados pelo mean shift.

    Um mean shift (agora só no espaço de características) é iniciado a
    partir de cada centróide do k-means. Centróides que convergem para
    o mesmo modo representam a mesma textura e são unidos; por isso
    o número final de regiões pode ser menor que K.

    Returns
    -------
    labels : ndarray (M*N,)
    modos : ndarray (R, D)
    """

    rng = np.random.default_rng(random_state)
    quantidade = min(max_amostras, len(dados_filtrados))
    amostra = dados_filtrados[
        rng.choice(len(dados_filtrados), quantidade, replace=False)
    ]

    modelo = MeanShift(
        bandwidth=banda,
        seeds=centroides_kmeans,
        bin_seeding=False,
        cluster_all=True,
        max_iter=300
    )

    modelo.fit(amostra)

    modos = modelo.cluster_centers_

    # Cada pixel vai para o modo mais próximo (em blocos, para
    # não estourar a memória).
    labels = np.empty(len(dados_filtrados), dtype=int)

    for inicio in range(0, len(dados_filtrados), 50000):
        bloco = dados_filtrados[inicio:inicio + 50000]
        distancias = (
            np.sum(bloco**2, axis=1)[:, None]
            - 2.0 * bloco @ modos.T
            + np.sum(modos**2, axis=1)[None, :]
        )
        labels[inicio:inicio + 50000] = np.argmin(distancias, axis=1)

    return labels, modos


# ----------------------------------------------------------------------
# 4. Limiarização e pós-processamento
# ----------------------------------------------------------------------

def converter_para_cinza(imagem_rgb):
    imagem = np.asarray(imagem_rgb, dtype=np.float64)
    if imagem.max() > 1:
        imagem = imagem / 255.0
    return (
        0.299 * imagem[:, :, 0]
        + 0.587 * imagem[:, :, 1]
        + 0.114 * imagem[:, :, 2]
    )


def detectar_bordas_regioes(mapa):
    """
    Marca os pixels que têm um vizinho (direita ou abaixo) com rótulo
    diferente. Gera bordas de 1 pixel de espessura.

    Returns
    -------
    ndarray bool (M, N)
    """

    bordas = np.zeros(mapa.shape, dtype=bool)
    bordas[:, :-1] |= mapa[:, 1:] != mapa[:, :-1]
    bordas[:-1, :] |= mapa[1:, :] != mapa[:-1, :]
    return bordas


def limiarizacao_local(
    imagem_rgb,
    mapa,
    tamanho_janela=7,
    largura_faixa=None
):
    """
    Limiarização especial do artigo: "cada pixel é limiarizado em
    função do nível de cinza médio de uma janela w x w centrada nele".

    Só é aplicada numa faixa estreita em torno das fronteiras, onde a
    classificação por textura é menos precisa (a janela dos filtros
    mistura as duas texturas). Para cada pixel da faixa:

      1. calcula-se o cinza médio m(p) na janela w x w;
      2. para cada região vizinha R calcula-se o cinza médio típico
         m_R (média de m sobre o interior de R);
      3. o pixel vai para a região cujo m_R está mais próximo de m(p).

    Com duas regiões isso é exatamente um limiar no ponto médio
    (m_A + m_B) / 2, daí o nome limiarização.

    Parameters
    ----------
    tamanho_janela : int
        w (ímpar). O artigo usa 7.
    largura_faixa : int ou None
        Distância máxima (pixels) à fronteira. None -> w.

    Returns
    -------
    ndarray (M, N) com o novo mapa de rótulos.
    """

    if tamanho_janela < 3 or tamanho_janela % 2 == 0:
        raise ValueError("O tamanho da janela deve ser ímpar e >= 3.")

    if largura_faixa is None:
        largura_faixa = tamanho_janela

    media_local = uniform_filter(
        converter_para_cinza(imagem_rgb),
        size=tamanho_janela,
        mode="reflect"
    )

    bordas = detectar_bordas_regioes(mapa)
    faixa = binary_dilation(bordas, iterations=largura_faixa)

    # Nível de cinza típico de cada região (fora da faixa de fronteira)
    rotulos = np.unique(mapa)
    nivel = np.full(mapa.max() + 1, np.nan)
    for r in rotulos:
        interior = (mapa == r) & ~faixa
        if not interior.any():
            interior = mapa == r
        nivel[r] = media_local[interior].mean()

    # Rótulos candidatos de cada pixel: os presentes numa vizinhança
    # quadrada de lado 2*largura_faixa + 1. Para cada candidato, o custo
    # é |m_R - m(p)|; rótulos ausentes da vizinhança têm custo infinito.
    lado = 2 * largura_faixa + 1
    custo = np.full((len(rotulos),) + mapa.shape, np.inf)

    for i, r in enumerate(rotulos):
        presente = uniform_filter((mapa == r).astype(float), size=lado) > 1e-9
        custo[i][presente] = np.abs(nivel[r] - media_local[presente])

    escolhido = rotulos[np.argmin(custo, axis=0)]

    novo = mapa.copy()
    novo[faixa] = escolhido[faixa]

    return novo


def remover_regioes_pequenas(mapa, area_minima):
    """
    Pós-processamento: cada componente conexa com menos de
    `area_minima` pixels é absorvida pela região vizinha com que
    mais faz fronteira.
    """

    mapa = mapa.copy()

    for _ in range(10):
        alterou = False

        for r in np.unique(mapa):
            componentes, quantidade = rotular_componentes(mapa == r)
            if quantidade == 0:
                continue
            areas = np.bincount(componentes.ravel())

            for c in np.nonzero(areas < area_minima)[0]:
                if c == 0:
                    continue
                regiao = componentes == c
                contorno = binary_dilation(regiao) & ~regiao
                vizinhos = mapa[contorno]
                if vizinhos.size:
                    mapa[regiao] = np.bincount(vizinhos).argmax()
                    alterou = True

        if not alterou:
            break

    # Renumera os rótulos como 0, 1, 2, ...
    _, renumerado = np.unique(mapa.ravel(), return_inverse=True)

    return renumerado.reshape(mapa.shape)


def filtro_moda(mapa, tamanho=9, iteracoes=2):
    """
    Pós-processamento: cada pixel recebe o rótulo mais frequente numa
    janela tamanho x tamanho. Alisa contornos serrilhados sem deslocar
    as fronteiras.
    """

    if tamanho < 3:
        return mapa

    rotulos = np.unique(mapa)

    for _ in range(iteracoes):
        contagem = np.stack([
            uniform_filter((mapa == r).astype(np.float32), size=tamanho)
            for r in rotulos
        ])
        mapa = rotulos[np.argmax(contagem, axis=0)]

    return mapa


def sobrepor_bordas(imagem_rgb, bordas, cor=(255, 255, 255)):
    """
    Sobrepõe as bordas detectadas na imagem original.

    Returns
    -------
    ndarray uint8 (M, N, 3)
    """

    imagem = np.asarray(imagem_rgb)

    if imagem.shape[:2] != bordas.shape:
        raise ValueError("Dimensões incompatíveis.")

    resultado = imagem.astype(np.float64)

    if resultado.max() <= 1:
        resultado = resultado * 255.0

    resultado = np.clip(resultado, 0, 255).astype(np.uint8)

    resultado[bordas] = cor

    return resultado


# ----------------------------------------------------------------------
# Pipeline completo
# ----------------------------------------------------------------------

def segmentar(
    caracteristicas,
    imagem_rgb,
    n_componentes=5,
    n_clusters=6,
    raio_espacial=10,
    banda=None,
    quantil_banda=0.07,
    tamanho_janela=7,
    refinar_bordas=True,
    tamanho_moda=9,
    area_minima=None,
    cor_bordas=(255, 255, 255),
    reducao_mean_shift=None
):
    """
    Pipeline completo de segmentação de texturas.

    Parameters
    ----------
    caracteristicas : ndarray
        Tensor (M, N, 3*K) vindo de extrair_caracteristicas().

    imagem_rgb : ndarray
        Imagem original (M, N, 3).

    n_componentes : int
        Número de componentes PCA: 4, 5 ou 6.

    n_clusters : int
        K do k-means. Use um valor um pouco maior que o número de
        texturas esperado; grupos equivalentes são unidos no mean shift.

    raio_espacial : int
        Raio (pixels) da janela espacial do mean shift.

    banda : float ou None
        Largura de banda do mean shift no espaço PCA. None -> estimada
        automaticamente com estimate_bandwidth(quantile=quantil_banda).
        Banda maior = menos regiões (texturas parecidas se fundem).

    tamanho_janela : int
        w da limiarização local (o artigo usa 7).

    refinar_bordas : bool
        Aplica ou não a limiarização local nas fronteiras.

    area_minima : int ou None
        Regiões menores que isso são absorvidas pelas vizinhas.
        None -> 0,5% da imagem.

    reducao_mean_shift : int ou None
        Fator de subamostragem usado só na filtragem mean shift (as
        características já são suaves, então isso quase não muda o
        resultado e acelera bastante). None -> automático.

    Returns
    -------
    dict com:
        'resultado'  : imagem com as bordas sobrepostas (M, N, 3)
        'kmeans'     : mapa de rótulos do k-means (M, N)
        'mean_shift' : mapa de rótulos após o mean shift (M, N)
        'final'      : mapa final após limiarização e pós-proc. (M, N)
        'bordas'     : máscara booleana das bordas (M, N)
    """

    if caracteristicas.ndim != 3:
        raise ValueError("Características devem ser um tensor 3D.")

    if imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != 3:
        raise ValueError("Imagem RGB deve possuir formato (M, N, 3).")

    M, N, _ = caracteristicas.shape

    if imagem_rgb.shape[:2] != (M, N):
        raise ValueError("Imagem e características incompatíveis.")

    # 1. PCA
    Z = reduzir_dimensionalidade(caracteristicas, n_componentes)

    # 2. k-means
    labels_kmeans, centroides = aplicar_kmeans(Z, n_clusters)

    # Largura de banda do mean shift
    if banda is None:
        rng = np.random.default_rng(0)
        amostra = Z[rng.choice(len(Z), min(3000, len(Z)), replace=False)]
        banda = float(estimate_bandwidth(amostra, quantile=quantil_banda))
    print("Banda do mean shift:", round(banda, 3))

    # 3. Mean shift: filtragem espacial + união dos grupos do k-means
    if reducao_mean_shift is None:
        reducao_mean_shift = max(1, int(round(max(M, N) / 256)))

    mapa_Z = Z.reshape(M, N, -1)
    f = reducao_mean_shift
    filtrado = filtrar_mean_shift(
        mapa_Z[::f, ::f],
        raio_espacial=max(2, raio_espacial // f),
        banda=banda
    )
    if f > 1:
        filtrado = zoom(
            filtrado,
            (M / filtrado.shape[0], N / filtrado.shape[1], 1),
            order=1
        )
    filtrado = filtrado[:M, :N].reshape(M * N, -1)

    labels_ms, modos = agrupar_modos(filtrado, centroides, banda)

    mapa_kmeans = labels_kmeans.reshape(M, N)
    mapa_ms = labels_ms.reshape(M, N)

    print("Grupos do k-means:", len(np.unique(labels_kmeans)),
          "| regiões após mean shift:", len(np.unique(labels_ms)))

    # 4. Limiarização local nas fronteiras
    mapa_final = mapa_ms
    if refinar_bordas:
        mapa_final = limiarizacao_local(imagem_rgb, mapa_final, tamanho_janela)

    # 5. Pós-processamento: alisa os contornos e remove regiões pequenas
    mapa_final = filtro_moda(mapa_final, tamanho_moda)

    if area_minima is None:
        area_minima = int(0.01 * M * N)
    mapa_final = remover_regioes_pequenas(mapa_final, area_minima)

    print("Regiões finais:", len(np.unique(mapa_final)))

    # 6. Bordas sobrepostas à imagem original
    bordas = detectar_bordas_regioes(mapa_final)
    resultado = sobrepor_bordas(imagem_rgb, bordas, cor_bordas)

    return {
        "resultado": resultado,
        "kmeans": mapa_kmeans,
        "mean_shift": mapa_ms,
        "final": mapa_final,
        "bordas": bordas,
    }
