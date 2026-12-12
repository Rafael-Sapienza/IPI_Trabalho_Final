import numpy as np
from scipy.ndimage import gaussian_filter


def rgb_para_ihs(imagem_rgb):
    """
    Converte uma imagem RGB para o espaço HSI.

    Parameters
    ----------
    imagem_rgb : ndarray
        Imagem de formato (M, N, 3).
        Aceita valores inteiros [0, 255] ou floats [0, 1].

    Returns
    -------
    I, H, S : tuple de ndarrays
        Três matrizes de formato (M, N).

        I: intensidade [0, 1]
        H: matiz [0, 2*pi]
        S: saturação [0, 1]
    """

    imagem = np.asarray(imagem_rgb)

    if imagem.ndim != 3 or imagem.shape[2] != 3:
        raise ValueError("A imagem deve possuir formato (M, N, 3).")

    imagem = imagem.astype(np.float64)

    if not np.all(np.isfinite(imagem)):
        raise ValueError("A imagem contém valores inválidos.")

    if imagem.min() < 0:
        raise ValueError("Os valores RGB não podem ser negativos.")

    if imagem.max() > 1:
        if imagem.max() > 255:
            raise ValueError("Os valores RGB devem estar entre 0 e 255.")
        imagem /= 255.0

    R = imagem[:, :, 0]
    G = imagem[:, :, 1]
    B = imagem[:, :, 2]

    # Intensidade
    I = (R + G + B) / 3.0

    soma = R + G + B

    # Saturação
    S = np.zeros_like(I)

    mascara = soma > 1e-12

    minimo = np.minimum(
        np.minimum(R, G),
        B
    )

    S[mascara] = (
        1.0 - 3.0 * minimo[mascara] / soma[mascara]
    )

    # Matiz
    numerador = np.sqrt(3.0) * (G - B)
    denominador = 2.0 * R - G - B

    H = np.mod(
        np.arctan2(numerador, denominador),
        2.0 * np.pi
    )

    # Matiz indefinida para pixels acromáticos
    H[S < 1e-12] = 0.0

    return I, H, S


def ihs_para_rb(I, H, S):
    """
    Converte as matrizes IHS para a representação
    de Biquatérnios Reduzidos.

    Returns
    -------
    a, b : ndarrays complexos

        q = a + b*j

        a = q_r + q_i*i
        b = q_j + q_k*i
    """

    # Equação (11) do artigo: f = I * e^{iH} * e^{kS}
    #
    # Com i^2 = k^2 = -1 e ik = -j (regras dos RBs, eq. 5):
    #   e^{iH} e^{kS} = (cosH + i senH)(cosS + k senS)
    #                 = cosH cosS + i senH cosS
    #                   - j senH senS + k cosH senS
    #
    # Logo q_r = I cosH cosS,  q_i = I senH cosS,
    #      q_j = -I senH senS, q_k = I cosH senS.

    cos_H = np.cos(H)
    sin_H = np.sin(H)

    cos_S = np.cos(S)
    sin_S = np.sin(S)

    # Primeiro número complexo:
    # a = q_r + q_i*i

    a = I * cos_S * (
        cos_H + 1j * sin_H
    )

    # Segundo número complexo:
    # b = q_j + q_k*i

    b = I * sin_S * (
        -sin_H + 1j * cos_H
    )

    return a, b


def drbft(a, b):
    """
    Reduced Biquaternion Fourier Transform.

    q = a + b*j

    A transformada RB é representada por dois arrays
    complexos obtidos através de duas FFTs 2D.

    Returns
    -------
    Fa, Fb : ndarrays complexos
    """

    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)

    return Fa, Fb


def idrbft(Fa, Fb):
    """
    Inverse Reduced Biquaternion Fourier Transform.

    Returns
    -------
    a, b : ndarrays complexos
    """

    a = np.fft.ifft2(Fa)
    b = np.fft.ifft2(Fb)

    return a, b



def criar_filtro_gabor(
    formato,
    frequencia,
    angulo,
    sigma=None,
    aspect_ratio=1.0
):
    """
    Cria a resposta em frequência de um filtro
    Daisy Petal Gabor.

    Parameters
    ----------
    formato : tuple
        (M, N), dimensões da imagem.

    frequencia : float
        Frequência central em ciclos/pixel.

    angulo : float
        Orientação em graus.

    sigma : float
        Escala da gaussiana.

    aspect_ratio : float
        Relação entre os eixos da gaussiana.

    Returns
    -------
    ndarray
        Resposta em frequência do filtro.
    """

    altura, largura = formato

    if frequencia <= 0:
        raise ValueError("A frequência deve ser positiva.")

    if aspect_ratio <= 0:
        raise ValueError("aspect_ratio deve ser positivo.")

    if sigma is None:
        sigma = 0.56 / frequencia

    if sigma <= 0:
        raise ValueError("sigma deve ser positivo.")

    # Frequências espaciais normalizadas
    fy = np.fft.fftshift(
        np.fft.fftfreq(altura)
    )

    fx = np.fft.fftshift(
        np.fft.fftfreq(largura)
    )

    U, V = np.meshgrid(fx, fy)

    # Conversão do ângulo para radianos
    theta = np.radians(angulo)

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    # Coordenadas rotacionadas
    U_rot = U * cos_theta + V * sin_theta

    V_rot = -U * sin_theta + V * cos_theta

    # Resposta em frequência do Daisy Petal Gabor
    H = np.exp(
        -2.0 * np.pi**2 * sigma**2
        * (
            (aspect_ratio * (U_rot - frequencia))**2
            + V_rot**2
        )
    )

    return H


def aplicar_filtro_gabor_rb(
    a,
    b,
    frequencia,
    angulo,
    sigma=None,
    aspect_ratio=1.0,
    espectro=None
):
    """
    Aplica um filtro Daisy Petal Gabor à imagem RB.

    espectro : tuple (Fa, Fb) ou None
        DRBFT já calculada da imagem. Como ela é a mesma para todos
        os canais, pode ser calculada uma única vez e reaproveitada.

    Returns
    -------
    a_filtrado, b_filtrado : ndarrays complexos
    """

    altura, largura = a.shape

    # DRBFT
    if espectro is None:
        Fa, Fb = drbft(a, b)
    else:
        Fa, Fb = espectro

    # Centraliza as frequências
    Fa_shift = np.fft.fftshift(Fa)
    Fb_shift = np.fft.fftshift(Fb)

    # Cria o filtro
    H = criar_filtro_gabor(
        (altura, largura),
        frequencia,
        angulo,
        sigma,
        aspect_ratio
    )

    # Filtragem no domínio da frequência
    Ga_shift = Fa_shift * H
    Gb_shift = Fb_shift * H

    # Retorna as frequências à organização original
    Ga = np.fft.ifftshift(Ga_shift)
    Gb = np.fft.ifftshift(Gb_shift)

    # IDRBFT
    a_filtrado, b_filtrado = idrbft(Ga, Gb)

    return a_filtrado, b_filtrado



def extrair_amplitudes(a, b):
    """
    Extrai as três amplitudes de uma imagem RB filtrada.

    Returns
    -------
    ndarray
        Tensor de formato (M, N, 3).

        Canal 0: amplitude RB completa.
        Canal 1: amplitude da primeira parte complexa.
        Canal 2: amplitude da segunda parte complexa.
    """

    amplitude_a = np.abs(a)
    amplitude_b = np.abs(b)

    amplitude_rb = np.sqrt(
        amplitude_a**2 + amplitude_b**2
    )

    amplitudes = np.stack(
        [
            amplitude_rb,
            amplitude_a,
            amplitude_b
        ],
        axis=-1
    )

    return amplitudes


def extrair_caracteristicas(
    imagem_rgb,
    canais,
    sigma=None,
    aspect_ratio=1.0,
    suavizacao=3.0
):
    """
    Pipeline completo de filtragem RB-Gabor.

    Parameters
    ----------
    imagem_rgb : ndarray
        Imagem RGB (M, N, 3).

    canais : list
        Lista de pares (frequencia, angulo).

    sigma : float ou None
        Escala da gaussiana dos filtros. None -> 0.56 / frequência
        (banda de 1 oitava), calculado separadamente para cada canal.

    aspect_ratio : float
        Relação entre os eixos da gaussiana.

    suavizacao : float
        Cada imagem de amplitude é suavizada por uma gaussiana de
        desvio suavizacao * sigma_do_canal (0 desliga). A amplitude
        de um Gabor ainda oscila dentro de uma mesma textura; a
        suavização transforma-a numa medida de "energia local"
        (como em Bovik et al. e Jain & Farrokhnia), deixando os
        vetores de uma mesma região muito mais parecidos entre si.

    Returns
    -------
    ndarray
        Tensor (M, N, 3 * num_canais).
    """

    # 1. RGB -> IHS
    I, H, S = rgb_para_ihs(imagem_rgb)

    # 2. IHS -> RB
    a, b = ihs_para_rb(I, H, S)

    # DRBFT calculada uma única vez para todos os canais
    espectro = drbft(a, b)

    altura, largura = I.shape

    # Tensor de características
    caracteristicas = np.zeros(
        (altura, largura, 3 * len(canais)),
        dtype=np.float64
    )

    # 3. Processamento de cada canal
    for i, (frequencia, angulo) in enumerate(canais):

        # Filtragem RB-Gabor
        a_filtrado, b_filtrado = aplicar_filtro_gabor_rb(
            a,
            b,
            frequencia,
            angulo,
            sigma,
            aspect_ratio,
            espectro
        )

        # Extração das três amplitudes
        amplitudes = extrair_amplitudes(
            a_filtrado,
            b_filtrado
        )

        # Suavização gaussiana (energia local)
        if suavizacao > 0:
            sigma_canal = sigma if sigma is not None else 0.56 / frequencia
            amplitudes = gaussian_filter(
                amplitudes,
                sigma=(suavizacao * sigma_canal,) * 2 + (0,),
                mode="reflect"
            )

        # Armazena as três características
        inicio = 3 * i
        fim = inicio + 3

        caracteristicas[:, :, inicio:fim] = amplitudes

    return caracteristicas
