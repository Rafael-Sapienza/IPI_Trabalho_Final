import numpy as np
from scipy.ndimage import gaussian_filter


def converter_para_cinza(imagem_rgb: np.ndarray) -> np.ndarray:
    """
    Converte uma imagem RGB para tons de cinza.

    Parameters
    ----------
    imagem_rgb : np.ndarray
        Imagem de formato (M, N, 3).

    Returns
    -------
    np.ndarray
        Imagem em tons de cinza, formato (M, N).
    """

    if imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != 3:
        raise ValueError("A imagem deve possuir formato (M, N, 3).")

    # Converte todos os elementos para float
    imagem = imagem_rgb.astype(np.float64)

    r = imagem[:, :, 0]
    g = imagem[:, :, 1]
    b = imagem[:, :, 2]

    cinza = 0.299 * r + 0.587 * g + 0.114 * b

    return cinza


def calcular_espectro(imagem_cinza: np.ndarray) -> np.ndarray:
    """
    Calcula a FFT 2D e o espectro de potência.

    Antes da FFT:
    - a média é subtraída (remove o componente DC);
    - aplica-se uma janela de Hann 2D. Sem ela, as bordas da imagem
      (que não é periódica) geram uma "cruz" de energia nos eixos
      do espectro, que o CSA confunde com picos de textura.

    Returns
    -------
    np.ndarray
        Espectro de potência com a frequência zero centralizada.
    """

    altura, largura = imagem_cinza.shape

    imagem = imagem_cinza - imagem_cinza.mean()

    janela = np.outer(np.hanning(altura), np.hanning(largura))

    # Aplica a FFT em 2 dimensões
    transformada = np.fft.fft2(imagem * janela)

    # Move a frequência 0 para o centro da imagem
    transformada = np.fft.fftshift(transformada)

    espectro = np.abs(transformada) ** 2

    return espectro


def detectar_pico_csa(espectro: np.ndarray) -> tuple[int, int]:
    """
    Localiza um pico utilizando o Converging Squares Algorithm
    (O'Gorman e Sanderson, 1984).

    A cada iteração, a região quadrada atual (lado n) é dividida em
    quatro sub-regiões sobrepostas de lado n - 1; escolhe-se aquela
    de maior soma (maior "densidade" de energia) e o processo
    continua até restar um único ponto.

    As somas são obtidas em O(1) com uma imagem integral, o que
    deixa o algoritmo rápido mesmo para espectros grandes.

    Returns
    -------
    tuple[int, int]
        Coordenadas (linha, coluna) do pico.
    """

    if espectro.ndim != 2:
        raise ValueError("O espectro deve ser uma matriz 2D.")

    if espectro.size == 0:
        raise ValueError("O espectro não pode estar vazio.")

    if not np.all(np.isfinite(espectro)):
        raise ValueError("O espectro contém valores inválidos.")

    # Imagem integral com uma linha/coluna de zeros no início:
    # soma(y0:y1, x0:x1) = I[y1,x1] - I[y0,x1] - I[y1,x0] + I[y0,x0]
    integral = np.zeros(
        (espectro.shape[0] + 1, espectro.shape[1] + 1)
    )
    integral[1:, 1:] = espectro.cumsum(axis=0).cumsum(axis=1)

    def soma(y0, x0, alt, larg):
        y1, x1 = y0 + alt, x0 + larg
        return (
            integral[y1, x1] - integral[y0, x1]
            - integral[y1, x0] + integral[y0, x0]
        )

    # Região inicial: matriz inteira
    linha, coluna = 0, 0
    altura, largura = espectro.shape

    while altura > 1 or largura > 1:

        # Lados das quatro regiões sobrepostas
        nova_altura = max(altura - 1, 1)
        nova_largura = max(largura - 1, 1)

        deslocamentos = [
            (0, 0),
            (0, largura - nova_largura),
            (altura - nova_altura, 0),
            (altura - nova_altura, largura - nova_largura)
        ]

        somas = [
            soma(linha + dy, coluna + dx, nova_altura, nova_largura)
            for dy, dx in deslocamentos
        ]

        # Região com maior densidade (maior soma)
        dy, dx = deslocamentos[int(np.argmax(somas))]

        linha += dy
        coluna += dx
        altura, largura = nova_altura, nova_largura

    return linha, coluna


def coordenadas_para_frequencia(
    linha: int,
    coluna: int,
    altura: int,
    largura: int
) -> tuple[float, float]:
    """
    Converte coordenadas do espectro em frequência radial
    (ciclos/pixel) e orientação (graus).

    A orientação é considerada módulo 180 graus, pois
    frequências opostas representam a mesma orientação
    de uma textura real.
    """

    frequencias_y = np.fft.fftshift(np.fft.fftfreq(altura))
    frequencias_x = np.fft.fftshift(np.fft.fftfreq(largura))

    fy = frequencias_y[linha]
    fx = frequencias_x[coluna]

    frequencia = np.sqrt(fx**2 + fy**2)

    angulo = np.degrees(np.arctan2(fy, fx)) % 180.0

    return float(frequencia), float(angulo)


def resposta_canal(formato, frequencia, angulo, sigma):
    """
    Resposta em frequência (centralizada) de um canal Gabor nas duas
    orientações opostas (angulo e angulo + 180). É usada para apagar
    do espectro a banda já coberta por um canal detectado.
    """

    altura, largura = formato

    fy = np.fft.fftshift(np.fft.fftfreq(altura))
    fx = np.fft.fftshift(np.fft.fftfreq(largura))
    U, V = np.meshgrid(fx, fy)

    resposta = np.zeros(formato)

    for theta in (np.radians(angulo), np.radians(angulo) + np.pi):
        U_rot = U * np.cos(theta) + V * np.sin(theta)
        V_rot = -U * np.sin(theta) + V * np.cos(theta)

        resposta = np.maximum(
            resposta,
            np.exp(
                -2.0 * np.pi**2 * sigma**2
                * ((U_rot - frequencia)**2 + V_rot**2)
            )
        )

    return resposta


def detectar_canais(
    imagem_rgb: np.ndarray,
    limiar_relativo: float = 0.02,
    frequencia_minima: float = 0.03,
    frequencia_maxima: float = 0.35,
    max_canais: int = 16,
    fator_sigma: float = 0.56,
    suavizacao_espectro: float = 2.0
) -> list[tuple[float, float]]:
    """
    Detecta canais espectrais em uma imagem RGB (seção 2.2 do artigo).

    Parameters
    ----------
    limiar_relativo : float
        A busca termina quando o pico encontrado tem potência menor
        que limiar_relativo vezes a potência do primeiro pico
        (limiar relativo de Tan, 1995).

    suavizacao_espectro : float
        Desvio (em amostras, para uma imagem de 512 px) da gaussiana
        aplicada ao espectro de potência antes da busca. 0 desliga.

    frequencia_minima, frequencia_maxima : float
        Faixa de frequências radiais permitida, em ciclos/pixel.
        Em imagens naturais quase toda a energia está perto da
        frequência zero; sem excluir essa região, o CSA só encontra
        "picos" com período do tamanho da imagem, que não descrevem
        textura nenhuma. 0.03 ciclos/pixel = período de ~33 pixels.

    max_canais : int
        Quantidade máxima de canais.

    fator_sigma : float
        sigma = fator_sigma / frequência (0.56 -> banda de 1 oitava).
        Usado para apagar do espectro a região coberta por cada canal
        já detectado, evitando canais redundantes.

    Returns
    -------
    list[tuple[float, float]]
        Lista de pares (frequência, ângulo).
    """

    cinza = converter_para_cinza(imagem_rgb)

    espectro = calcular_espectro(cinza)

    altura, largura = espectro.shape

    # Densidade de energia: o espectro é levemente suavizado. Texturas
    # naturais espalham a energia numa região do espectro, enquanto
    # texturas periódicas geram picos estreitos e altíssimos; sem a
    # suavização, esses picos estreitos dominam o limiar relativo e as
    # demais texturas ficam sem canal.
    if suavizacao_espectro > 0:
        espectro = gaussian_filter(
            espectro,
            suavizacao_espectro * max(altura, largura) / 512.0
        )

    # Frequência radial de cada posição do espectro
    fy = np.fft.fftshift(np.fft.fftfreq(altura))
    fx = np.fft.fftshift(np.fft.fftfreq(largura))
    U, V = np.meshgrid(fx, fy)
    raio = np.sqrt(U**2 + V**2)

    # Mantém apenas a faixa de frequências de interesse
    faixa = (raio >= frequencia_minima) & (raio <= frequencia_maxima)

    # Cópia para que a supressão não altere o espectro original
    espectro_trabalho = np.where(faixa, espectro, 0.0)

    if np.max(espectro_trabalho) <= 0:
        return []

    canais = []
    intensidade_inicial = None

    for _ in range(max_canais):

        # Encontra o próximo pico
        linha, coluna = detectar_pico_csa(espectro_trabalho)

        intensidade = espectro_trabalho[linha, coluna]

        if intensidade_inicial is None:
            intensidade_inicial = intensidade

        # Critério de parada por limiar relativo
        if intensidade <= 0 or intensidade < limiar_relativo * intensidade_inicial:
            break

        frequencia, angulo = coordenadas_para_frequencia(
            linha,
            coluna,
            altura,
            largura
        )

        canais.append((frequencia, angulo))

        # Suprime o pico, o simétrico e toda a banda coberta pelo canal
        sigma = fator_sigma / frequencia
        espectro_trabalho *= 1.0 - resposta_canal(
            espectro.shape, frequencia, angulo, sigma
        )

    return canais
