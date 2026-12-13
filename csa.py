"""
csa.py — Detecção automática dos canais de Gabor (Seção 2.2 do artigo).

A partir do espectro de potência da imagem em tons de cinza, encontra os picos
espectrais com o Converging Squares Algorithm (CSA, O'Gorman & Sanderson, 1984).
Cada pico define um canal: a frequência e a orientação de um filtro de Gabor
do banco usado na etapa seguinte (rb_gabor.py).

Função principal
----------------
    detectar_canais(rgb) -> [(F, theta), ...]

    Entrada:
        rgb    imagem RGB, array (M, N, 3), valores float em [0, 1]
               (use carregar_imagem(), que já converte o BGR do OpenCV para RGB)

    Saída:
        lista de canais, um por pico encontrado, em que
        F      frequência radial em ciclos/pixel (mesma convenção de np.fft.fftfreq)
        theta  orientação em GRAUS, no intervalo [0, 180)
               (use em_graus=False para receber em radianos)

    Convenção dos eixos: u acompanha as colunas (x) e v acompanha as linhas
    (y, para baixo). theta é o ângulo do vetor (u, v), o mesmo da Eq. 1 do
    artigo: x' = x·cos(theta) + y·sin(theta).

Exemplo de uso em outro módulo
------------------------------
    from csa import carregar_imagem, detectar_canais

    rgb = carregar_imagem("Imagens/mosaico_1.png")
    canais = detectar_canais(rgb)
    for F, theta in canais:
        ...  # criar um filtro de Gabor centrado em (F, theta)

Etapas
------
    1. espectro():             cinza -> remove a média -> janela de Hanning -> |FFT|²
    2. preparar():             suaviza o espectro, branqueia (opcional, × F**expoente)
                               e mantém só a faixa F_MIN <= F <= F_MAX
    3. csa():                  acha UM pico com o Converging Squares Algorithm
    4. detectar_canais_csa():  roda o CSA em laço; após cada pico, apaga do espectro
                               a banda coberta pelo filtro desse canal (o pico e o
                               simétrico), até o critério de parada

Parâmetros (constantes no topo do arquivo; podem ser passados na chamada)
-------------------------------------------------------------------------
    F_MIN        frequências abaixo disso são ignoradas (DC, variações lentas
                 de brilho, fronteiras do mosaico)
    F_MAX        frequências acima disso são ignoradas (quase só ruído)
    EXP          expoente do branqueamento; compensa a queda de energia com a
                 frequência típica de texturas naturais (0 = desliga)
    SUAVIZACAO   desvio da gaussiana aplicada ao espectro (para imagem de 512 px;
                 escala com o tamanho); transforma picos estreitos em densidade
                 de energia (0 = desliga)
    ALFA         limiar relativo de parada: para quando a intensidade do pico
                 atual < ALFA × intensidade do primeiro pico
    FATOR_SIGMA  sigma = FATOR_SIGMA / F (0.56 -> banda de 1 oitava); define a
                 região do espectro apagada por cada canal. Deve ser o mesmo
                 valor usado nos filtros de Gabor de rb_gabor.py
    MAX_CANAIS   limite de segurança para o número de canais

Adaptações em relação ao artigo
-------------------------------
    - Critério de parada: o artigo cita um "limiar relativo" descrito em
      Tan (1995), sem detalhá-lo; aqui usamos ALFA × intensidade do 1º pico.
    - Janela de Hanning, suavização do espectro, faixa [F_MIN, F_MAX],
      branqueamento opcional e supressão de cada canal pela banda do seu
      filtro não aparecem no artigo; foram adicionados porque, sem eles, o
      espectro de texturas naturais leva o CSA a achar picos colados no
      centro, canais duplicados ou a ignorar texturas de energia espalhada.

Uso direto (para testes e figuras)
----------------------------------
    python csa.py                          -> usa a imagem padrão
    python csa.py Imagens/mosaico_1.png    -> usa a imagem indicada
"""



import sys

from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import cv2



"""
Parametros ideais para cada imagem de mosaico:


Parâmetro	mosaico1	mosaico2	mosaico3	mosaico4

EXP	        0,5	        0	        1	        1
ALFA	    0,005	    0,01	    0,005	    0,005
MAX_CANAIS	16	        16	        24	        24

F_MIN	    0,01	    0,01	    0,01	    0,02
F_MAX	    0,35	    0,35	    0,35	    0,45
SUAVIZACAO	2	        0	        4	        2

"""


# Parâmetros default do CSA (podem ser alterados na chamada das funções)

EXP = 0
ALFA = 0.01
MAX_CANAIS = 16

F_MIN = 0.01
F_MAX = 0.35
SUAVIZACAO = 0.0


FATOR_SIGMA = 0.56


def carregar_imagem(caminho):
    img = cv2.imread(caminho)
    if img is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {caminho}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(float) / 255.0


def grade_frequencias(H, W):
    """Frequência (u, v) de cada posição do espectro centralizado, em ciclos/pixel.
    u acompanha as colunas e v as linhas (mesma convenção do np.fft.fftfreq)."""
    v = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    u = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    return np.broadcast_to(u, (H, W)), np.broadcast_to(v, (H, W))

def espectro(rgb, usar_janela=False):
    """Calcula o espectro de potência da imagem rgb.
    Se usar_janela=True, aplica uma janela de Hanning antes da FFT.
    """
    g = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    g = g - g.mean()
    if usar_janela:
        jan = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
        g = g * jan
    F = np.fft.fft2(g)
    F = np.fft.fftshift(F)
    return np.abs(F) ** 2




def preparar(P, f_min=F_MIN, f_max=F_MAX, expoente=EXP, suavizacao=SUAVIZACAO):
    """Prepara o espectro para o CSA: suaviza, (opcionalmente) branqueia e
    mantém só a faixa de frequências [f_min, f_max]."""
    P = P.copy()
    H, W = P.shape

    if suavizacao > 0:
        s = suavizacao * max(H, W) / 512.0         # escala com o tamanho da imagem
        P = cv2.GaussianBlur(P, (0, 0), s)

    u, v = grade_frequencias(H, W)
    F = np.hypot(u, v)

    P = P * F ** expoente                          # branqueamento (EXP = 0 desliga)
    P[(F < f_min) | (F > f_max)] = 0               # mantém só a faixa de interesse
    return P



def soma(S, y, x, h, w):
    """Soma de P no retângulo de canto (y, x), altura h e largura w."""
    return S[y + h, x + w] - S[y, x + w] - S[y + h, x] + S[y, x]

def csa(P, historico=None):

    H, W = P.shape

    S = np.zeros((H + 1, W + 1))
    S[1:, 1:] = P.cumsum(axis=0).cumsum(axis=1)



    # Começa com um retângulo do tamanho do espectro inteiro
    y, x = 0, 0
    h, w = H, W

    while h > 1 or w > 1:
        if historico is not None:
            historico.append((y, x, h, w))

        nh, nw = max(h - 1, 1), max(w - 1, 1)     # novo tamanho: 1 pixel menor
        candidatos = [
            (y,          x),
            (y,          x + w - nw),
            (y + h - nh, x),
            (y + h - nh, x + w - nw),
        ]

        # fica com o candidato de maior energia
        y, x = max(candidatos, key=lambda c: soma(S, c[0], c[1], nh, nw))
        h, w = nh, nw

    return y, x


def resposta_canal(formato, F0, theta, fator_sigma=FATOR_SIGMA):
    """Resposta em frequência do filtro de Gabor do canal (F0, theta), nos dois
    lóbulos (theta e theta + π). Vale 1 no centro do canal e cai para 0 longe dele.
    É usada para apagar do espectro a banda já coberta por um canal."""
    u, v = grade_frequencias(*formato)
    sigma = fator_sigma / F0                       # banda de 1 oitava
    resposta = np.zeros(formato)
    for t in (theta, theta + np.pi):               # o pico e o seu simétrico
        u_rot = u * np.cos(t) + v * np.sin(t)      # gira os eixos para a direção do canal
        v_rot = -u * np.sin(t) + v * np.cos(t)
        lobulo = np.exp(-2 * np.pi**2 * sigma**2 * ((u_rot - F0)**2 + v_rot**2))  # Eq. 3, λ = 1
        resposta = np.maximum(resposta, lobulo)
    return resposta

def detectar_canais_csa(Q, alfa=ALFA, max_canais=MAX_CANAIS, fator_sigma=FATOR_SIGMA):
    """Acha vários picos no espectro preparado, rodando o CSA em laço.

    alfa:        para quando a intensidade do pico < alfa × intensidade do 1º pico
    fator_sigma: largura dos filtros (define quanto do espectro cada canal apaga)
    Saída:       lista [(F, θ), ...], F em ciclos/pixel, θ em radianos [0, π)
    """
    Q = Q.copy()
    H, W = Q.shape
    u_grade, v_grade = grade_frequencias(H, W)

    canais = []
    ref = None

    for _ in range(max_canais):
        y, x = csa(Q)
        intensidade = Q[y, x]            # o espectro já foi suavizado em preparar()

        if ref is None:
            ref = intensidade
        if intensidade <= 0 or intensidade < alfa * ref:
            break

        u, v = u_grade[y, x], v_grade[y, x]
        F = np.hypot(u, v)
        theta = np.arctan2(v, u) % np.pi
        canais.append((F, theta))

        # apaga a banda coberta pelo filtro desse canal (o pico e o simétrico)
        Q *= 1.0 - resposta_canal(Q.shape, F, theta, fator_sigma)

    return canais


def detectar_canais(rgb, f_min=F_MIN, f_max=F_MAX, expoente=EXP,
                    suavizacao=SUAVIZACAO, alfa=ALFA,
                    max_canais=MAX_CANAIS, fator_sigma=FATOR_SIGMA,
                    em_graus=True):
    P = espectro(rgb, usar_janela=True)
    Q = preparar(P, f_min, f_max, expoente, suavizacao)
    canais = detectar_canais_csa(Q, alfa, max_canais, fator_sigma)   # radianos
    if em_graus:
        canais = [(float(F), float(np.degrees(theta))) for F, theta in canais]
    return canais

########################################
#        Exibição de resultados        #
########################################



def mostrar_espectro(rgb, titulo):
    """Mostra a imagem e o espectro com e sem janela, lado a lado."""
    P_sem = espectro(rgb, usar_janela=False)
    P_com = espectro(rgb, usar_janela=True)

    M, N = rgb.shape[:2]
    # eixos em ciclos/pixel, para ler F direto no gráfico
    extent = [-0.5, 0.5, 0.5, -0.5]

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(rgb)
    ax[0].set_title(titulo)
    ax[0].axis("off")

    ax[1].imshow(np.log1p(P_sem), cmap="gray", extent=extent)
    ax[1].set_title("Espectro SEM janela (repare na cruz)")
    ax[1].set_xlabel("u (ciclos/pixel)")
    ax[1].set_ylabel("v (ciclos/pixel)")

    ax[2].imshow(np.log1p(P_com), cmap="gray", extent=extent)
    ax[2].set_title("Espectro COM janela de Hanning")
    ax[2].set_xlabel("u (ciclos/pixel)")
    ax[2].set_ylabel("v (ciclos/pixel)")

    plt.tight_layout()
    plt.show()

def mostrar_canais(rgb, **parametros):
    """Mostra os canais encontrados sobre o espectro preparado."""
    parametros.pop("em_graus", None)
    canais = detectar_canais(rgb, em_graus=True, **parametros)
    Q = preparar(espectro(rgb, usar_janela=True),
                 parametros.get("f_min", F_MIN),
                 parametros.get("f_max", F_MAX),
                 parametros.get("expoente", EXP),
                 parametros.get("suavizacao", SUAVIZACAO))
    fator_sigma = parametros.get("fator_sigma", FATOR_SIGMA)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(np.log1p(Q), cmap="gray", extent=[-0.5, 0.5, 0.5, -0.5])
    for i, (F, theta_graus) in enumerate(canais, start=1):
        theta = np.radians(theta_graus)
        largura = F / (2 * np.pi * fator_sigma)          # largura de banda do filtro
        for s in (1, -1):                                 # o pico e o simétrico
            u, v = s * F * np.cos(theta), s * F * np.sin(theta)
            ax.add_patch(plt.Circle((u, v), largura, fill=False, edgecolor="red"))
            ax.text(u, v, str(i), color="yellow", ha="center", va="center", fontsize=12)
    ax.set_title(f"{len(canais)} canais encontrados")
    ax.set_xlabel("u (ciclos/pixel)")
    ax.set_ylabel("v (ciclos/pixel)")
    plt.tight_layout()
    plt.show()
    return canais

def mostrar_preparacao(rgb, f_min=F_MIN):
    """Mostra o espectro antes e depois da preparação."""
    P = espectro(rgb, usar_janela=True)
    Q = preparar(P, f_min)
    extent = [-0.5, 0.5, 0.5, -0.5]

    # teste numérico rápido: onde está o ponto mais forte que sobrou?
    H, W = Q.shape
    y, x = np.unravel_index(np.argmax(Q), Q.shape)   # linha e coluna do máximo
    u, v = (x - W // 2) / W, (y - H // 2) / H
    F = np.hypot(u, v)
    theta = np.rad2deg(np.arctan2(v, u) % np.pi)
    print(f"Máximo do espectro preparado: F = {F:.3f} ciclos/pixel, θ = {theta:.1f}°")

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(np.log1p(P), cmap="gray", extent=extent)
    ax[0].set_title("Espectro com janela")
    ax[1].imshow(np.log1p(Q), cmap="gray", extent=extent)
    ax[1].set_title(f"Preparado (f_min = {f_min})")
    for a in ax:
        a.set_xlabel("u (ciclos/pixel)")
        a.set_ylabel("v (ciclos/pixel)")
    plt.tight_layout()
    plt.show()

def mostrar_csa(rgb, f_min=F_MIN):
    """Roda o CSA no espectro preparado e mostra o caminho dos quadrados."""
    Q = preparar(espectro(rgb, usar_janela=True), f_min)
    H, W = Q.shape

    hist = []
    y, x = csa(Q, historico=hist)

    u, v = (x - W // 2) / W, (y - H // 2) / H
    F = np.hypot(u, v)
    theta = np.rad2deg(np.arctan2(v, u) % np.pi)
    # print(f"Pico do CSA: linha {y}, coluna {x} -> F = {F:.3f} ciclos/pixel, θ = {theta:.1f}°")

    ym, xm = np.unravel_index(np.argmax(Q), Q.shape)   # máximo absoluto, para comparar

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(np.log1p(Q), cmap="gray")
    # desenha 8 quadrados ao longo do caminho, do primeiro ao último
    for i in np.linspace(0, len(hist) - 1, 8).astype(int):
        yy, xx, hh, ww = hist[i]
        ax.add_patch(Rectangle((xx - 0.5, yy - 0.5), ww, hh,
                               fill=False, edgecolor="yellow", linewidth=1))
    ax.plot(x, y, "r+", markersize=20, markeredgewidth=2, label="pico do CSA")
    ax.plot(xm, ym, "cx", markersize=12, markeredgewidth=2, label="máximo absoluto")
    ax.legend(loc="lower right")
    ax.set_title(f"CSA: F = {F:.3f}, θ = {theta:.1f}°")
    plt.tight_layout()
    plt.show()

def mostrar_resposta_canais(rgb, canais):
    """
    Filtra a imagem (em cinza) com uma gaussiana em cada (F, θ) e mostra
    onde cada canal responde. É só para conferência visual.
    """

    if not canais:
        print("Nenhum canal para mostrar."); return

    g = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    M, N = g.shape
    u = np.fft.fftfreq(N)[None, :]          # mesma convenção: u nas colunas
    v = np.fft.fftfreq(M)[:, None]          # v nas linhas
    G = np.fft.fft2(g - g.mean())

    n = len(canais)
    fig, ax = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 3))
    ax[0].imshow(rgb)
    ax[0].set_title("imagem")
    for i, (F, theta_graus) in enumerate(canais, start=1):
        theta = np.radians(theta_graus)
        u0, v0 = F * np.cos(theta), F * np.sin(theta)
        sigma_f = F / (2 * np.pi * FATOR_SIGMA)     # mesma banda do filtro real
        H = np.exp(-((u - u0) ** 2 + (v - v0) ** 2) / (2 * sigma_f ** 2))
        resposta = np.abs(np.fft.ifft2(G * H))     # amplitude da saída do filtro
        ax[i].imshow(resposta, cmap="gray")
        ax[i].set_title(f"{i}: F={F:.2f}, θ={theta_graus:.0f}°")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        caminho = sys.argv[1]
        rgb = carregar_imagem(caminho)
        titulo = caminho
    else:
        caminho = "Imagens/mosaico1.png"
        rgb = carregar_imagem(caminho)
        titulo = "imagem de teste"

    # canais = mostrar_canais(rgb, expoente=1, alfa=0.1, suavizacao=2.0, fator_sigma=0.56, f_min=0.03, f_max=0.35)
    canais = mostrar_canais(rgb)

    print(f"Foram achados {len(canais)} canais")

    for F, theta in canais:
        print(f"  F = {F:.3f}, θ = {theta:.1f}°")

    mostrar_resposta_canais(rgb, canais)
