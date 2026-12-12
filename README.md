# Segmentação de Texturas Coloridas com Filtros Quatérnio-Gabor

Trabalho final da disciplina **Introdução ao Processamento de Imagens** (UnB).
Implementação em Python do artigo:

> Wang Hui, Wang Xiao-Hui, Zhou Yue, Yang Jie.
> *Color Texture Segmentation Using Quaternion-Gabor Filters.*
> IEEE International Conference on Image Processing (ICIP), 2006, pp. 745–748.

![Etapas da segmentação no mosaico 2](docs/mosaico2_etapas.png)

---

## Sumário

1. [A ideia em poucas palavras](#1-a-ideia-em-poucas-palavras)
2. [Como executar](#2-como-executar)
3. [O algoritmo passo a passo](#3-o-algoritmo-passo-a-passo)
4. [Resultados](#4-resultados)
5. [Decisões de implementação](#5-decisões-de-implementação)
6. [Estrutura do projeto](#6-estrutura-do-projeto)
7. [Parâmetros principais](#7-parâmetros-principais)
8. [Limitações](#8-limitações)
9. [Referências](#9-referências)

---

## 1. A ideia em poucas palavras

Uma **textura** é um padrão que se repete: as tiras de uma palha trançada,
os fios de um tecido, as ondas da água, os furos de uma placa. Quase toda
textura pode ser descrita como uma mistura de **padrões de ondulação**, ou
seja, ondas com uma certa **frequência** (quantas vezes o padrão se repete
por pixel) e uma certa **orientação** (em que direção ele se repete).

Este projeto segmenta uma imagem colorida separando as regiões que têm
**padrões de ondulação diferentes**. Para isso:

1. descobre quais padrões de onda existem na imagem (frequências e
   orientações dominantes);
2. mede, em cada pixel, **quanto de cada padrão** existe ao seu redor,
   usando **filtros de Gabor**;
3. agrupa os pixels que têm "assinaturas" parecidas (PCA + k-means +
   mean shift);
4. desenha as fronteiras entre os grupos sobre a imagem original.

A novidade do artigo é fazer a filtragem **com a cor inteira de uma vez**,
representando cada pixel como um **biquatérnion reduzido** em vez de
processar R, G e B separadamente ou converter a imagem para tons de cinza.

---

## 2. Como executar

Requer Python 3.10 ou mais recente.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Segmentar uma imagem:

```powershell
python main.py imagens/mosaico2.png
```

Opcionalmente, o segundo argumento define o K do k-means (padrão: 6):

```powershell
python main.py imagens/mosaico1.png 8
```

O programa:

- imprime os canais (frequência e orientação) encontrados;
- mostra as imagens de característica de cada canal, o resultado do
  k-means, o resultado após o mean shift e a segmentação final;
- salva essas figuras na pasta `resultados/`;
- se existir um mapa de verdade `<nome>_gt.png` ao lado da imagem,
  imprime a **acurácia** de cada etapa.

Para recriar os mosaicos de teste a partir das texturas do VisTex:

```powershell
python criar_mosaicos.py
```

---

## 3. O algoritmo passo a passo

O artigo divide o método em oito etapas:

```
Imagem RGB
   │
   ├─► 1. Detecção dos picos espectrais (CSA) ──► lista de canais (f, θ)
   │
   └─► RGB → HSI → biquatérnio
          │
          ▼
       2. Filtragem multicanal Quatérnio-Gabor (via FFT)
          │
          ▼
       3. Agrupamento dos canais: 3 amplitudes por canal e por pixel
          │
          ▼
       4. Redução de dimensionalidade (PCA)
          │
          ▼
       5. Agrupamento k-means ("textons")
          │
          ▼
       6. Suavização por mean shift
          │
          ▼
       7. Limiarização local (janela 7×7)
          │
          ▼
       8. Pós-processamento ──► bordas sobrepostas à imagem
```

### 3.1. Etapa 1: quais padrões de onda existem na imagem? (`csa.py`)

Antes de filtrar, é preciso saber **quais** filtros usar. Para isso, a
imagem é convertida para tons de cinza e calcula-se o seu **espectro de
potência** $|F(u,v)|^2$ com a FFT.

No espectro, cada padrão de ondulação aparece como um **pico de energia**.
A distância do pico ao centro é a frequência $F$ do padrão, e o ângulo do
pico é a orientação $\theta$ do padrão. Por exemplo, listras verticais com
período de 10 pixels geram um pico em $F = 0{,}1$ ciclos/pixel e
$\theta = 0°$.

Os picos são localizados com o **Converging Squares Algorithm (CSA)**, de
O'Gorman e Sanderson:

1. começa com um quadrado do tamanho do espectro inteiro;
2. divide-o em quatro quadrados sobrepostos, um pixel menores;
3. fica com o quadrado de **maior energia total**;
4. repete até restar um único ponto, que é o pico.

Depois que um pico é encontrado, a região do espectro coberta por aquele
canal é apagada, e o CSA procura o próximo. A busca termina quando o pico
encontrado tem menos de 2% da energia do primeiro pico (o "limiar relativo"
de Tan, 1995) ou quando se atinge o número máximo de canais.

Assim, **o número de canais e seus parâmetros são escolhidos
automaticamente** a partir da própria imagem. Cada canal é um par
(frequência $F$, orientação $\theta$).

### 3.2. Etapa 2: o filtro de Gabor (`rb_gabor.py`)

#### Uma onda, limitada por uma gaussiana

Para medir quanto de um padrão de onda existe em cada ponto da imagem,
fazemos a **convolução** da imagem com um **filtro de Gabor**. O filtro é o
**produto de duas funções**:

```math
h(x,y) = \underbrace{g(x',y')}_{\text{gaussiana}} \cdot
\underbrace{\exp\left(2\pi j F x'\right)}_{\text{exponencial complexa}}
```

com as coordenadas giradas pelo ângulo $\theta$:

```math
x' = x\cos\theta + y\sin\theta, \qquad y' = -x\sin\theta + y\cos\theta
```

- A **exponencial complexa** $e^{2\pi j F x'} = \cos(2\pi F x') + j\sin(2\pi F x')$
  é uma onda perfeita, com frequência $F$ e orientação $\theta$. Sozinha,
  ela "procura" aquele padrão de ondulação, mas na imagem inteira: diz
  **se** o padrão existe, mas não **onde**.

- A **gaussiana** limita a onda a uma pequena vizinhança:

  ```math
  g(x,y) = \frac{1}{2\pi\lambda\sigma^2}
  \exp\left(-\frac{(x/\lambda)^2 + y^2}{2\sigma^2}\right)
  ```

  Com ela, a resposta do filtro num pixel só depende do que está **ao
  redor** desse pixel. É isso que permite dizer **onde** o padrão está.
  $\sigma$ controla o tamanho da vizinhança e $\lambda$ o alongamento.

Quando a vizinhança de um pixel contém o padrão de onda procurado, a
resposta do filtro tem **amplitude alta**. Quando não contém, a amplitude
é baixa. Com vários filtros (um por canal), cada pixel recebe um conjunto
de medidas que descreve a textura ao seu redor.

Usamos $\sigma = 0{,}56 / F$, o que dá ao filtro uma largura de banda de
1 oitava: padrões de alta frequência (finos) usam janelas pequenas, e
padrões de baixa frequência (largos) usam janelas grandes.

#### Por que ir para o domínio da frequência?

A convolução direta é **muito cara**. Um filtro com $\sigma = 15$ pixels
precisa de um núcleo de cerca de $90 \times 90$ pixels. Isso dá mais de
8 mil multiplicações **por pixel e por canal**: numa imagem de
$512 \times 512$ com 16 canais, são dezenas de bilhões de operações.

Pelo **teorema da convolução**, uma convolução no espaço vira uma
**multiplicação ponto a ponto** no domínio da frequência:

```math
f * h \;\;\xrightarrow{\;\text{FFT}\;}\;\; F(u,v)\cdot H(u,v)
```

Então basta:

1. calcular a FFT da imagem (**uma única vez**);
2. multiplicar pelo filtro já escrito no domínio da frequência;
3. voltar com a FFT inversa.

Com a FFT, o custo cai para $O(MN \log MN)$. E o filtro de Gabor tem uma
forma muito simples no domínio da frequência: é uma **gaussiana centrada
no ponto $(F, \theta)$**, a "pétala" do chamado filtro *daisy petal*:

```math
H(u,v) = \exp\left\{-2\pi^2\sigma^2\left[(u' - F)^2\lambda^2 + v'^2\right]\right\}
```

Ou seja, filtrar é "recortar" do espectro da imagem uma pequena região em
volta da frequência e da orientação do canal.

### 3.3. Por que biquatérnios? (`rb_gabor.py`)

#### O problema da cor

A FFT e o teorema da convolução valem para números reais ou complexos. Mas
um pixel colorido tem **três valores**. Filtrar R, G e B separadamente
ignora a relação entre os canais de cor. O ideal é tratar a cor de cada
pixel como **um único número**.

#### Do RGB para o HSI

A imagem é convertida para o espaço **HSI**:

- **I** (intensidade): o brilho, entre 0 e 1;
- **H** (matiz): a "cor" propriamente dita, um **ângulo** entre 0 e $2\pi$;
- **S** (saturação): a pureza da cor, entre 0 e 1, também usada como ângulo.

São três parâmetros: uma magnitude (I) e dois ângulos (H e S).

#### Do HSI para o biquatérnio reduzido

Um **biquatérnio reduzido** (*reduced biquaternion*, RB) é um número com
quatro componentes:

```math
q = q_r + q_i\, i + q_j\, j + q_k\, k
```

com as regras de multiplicação

```math
i^2 = k^2 = -1,\quad j^2 = 1,\quad ij = ji = k,\quad jk = kj = i,\quad ik = ki = -j
```

Os três parâmetros HSI cabem naturalmente nesse número, do mesmo jeito que
um módulo e um ângulo formam um número complexo em forma polar (eq. 11 do
artigo):

```math
f(m,n) = I \cdot e^{iH} \cdot e^{kS}
```

Expandindo com as regras acima, obtemos as quatro componentes:

```math
q_r = I\cos H\cos S,\quad
q_i = I\sin H\cos S,\quad
q_j = -I\sin H\sin S,\quad
q_k = I\cos H\sin S
```

#### A grande vantagem: a FFT vira duas FFTs comuns

Os **quatérnios** de Hamilton, mais conhecidos, **não são comutativos**
($ab \neq ba$). Com eles, o teorema da convolução não vale da forma
simples, e a filtragem fica complicada. Os biquatérnios reduzidos **são
comutativos**. Por isso o teorema da convolução continua valendo.

Além disso, qualquer RB pode ser escrito como **dois números complexos**:

```math
q = \underbrace{(q_r + q_i\, i)}_{a} + \underbrace{(q_j + q_k\, i)}_{b}\; j
```

Assim, a **transformada de Fourier de biquatérnios (DRBFT)** é
simplesmente a **soma de duas FFTs complexas comuns** (eq. 8 do artigo):

```math
\text{DRBFT}\{f\} = \text{FFT}\{a\} + \text{FFT}\{b\}\, j
```

Na prática, o código guarda `a` e `b` como dois arrays complexos do NumPy
e usa `np.fft.fft2` em cada um. A filtragem de cada canal é:

```math
g = \text{IDRBFT}\left\{\text{DRBFT}\{f\} \cdot H\right\}
\;=\; \text{IFFT}\{\text{FFT}\{a\}\cdot H\} + \text{IFFT}\{\text{FFT}\{b\}\cdot H\}\, j
```

### 3.4. Etapa 3: três amplitudes por pixel e por canal

A saída de cada canal, em cada pixel, é outro biquatérnio
$g = a' + b'\thinspace j$. Dele extraímos **três amplitudes (normas)**:

| Característica | Fórmula | Significado |
|---|---|---|
| Amplitude RB completa | $\sqrt{\lvert a'\rvert^2 + \lvert b'\rvert^2}$ | energia total do padrão |
| Amplitude da 1ª parte | $\lvert a'\rvert = \lvert q_r + q_i\thinspace  i\rvert$ | parte ligada a $\cos S$ (cor menos saturada) |
| Amplitude da 2ª parte | $\lvert b'\rvert = \lvert q_j + q_k\thinspace  i\rvert$ | parte ligada a $\sin S$ (cor mais saturada) |

Segundo o artigo, usar três amplitudes em vez de uma dá mais poder de
discriminação. Com $K$ canais, **cada pixel passa a ser descrito por um
vetor de $3K$ números**. No mosaico 1, são 16 canais, ou seja, 48
características por pixel.

Antes de seguir, cada imagem de amplitude é suavizada por uma gaussiana
(veja a [seção 5](#5-decisões-de-implementação)).

![Amplitude RB de cada canal no mosaico 2](docs/mosaico2_caracteristicas.png)

Na figura acima, cada canal "acende" nas regiões onde o seu padrão de onda
está presente. O círculo de juta, por exemplo, responde fortemente aos
canais de alta frequência.

### 3.5. Etapa 4: PCA (`segmentation.py`)

As $3K$ características são **muito redundantes**: canais vizinhos no
espectro se sobrepõem, e as três amplitudes de um mesmo canal são
correlacionadas. Por isso:

1. cada característica é **padronizada** (média 0, desvio 1), para que
   nenhum canal domine só por ter valores maiores;
2. a **Análise de Componentes Principais (PCA)** projeta os vetores nas
   direções de maior variância, reduzindo para **5 dimensões** (o artigo
   recomenda 4, 5 ou 6).

Nos mosaicos de teste, 5 componentes guardam cerca de 90% da variância das
48 características originais.

### 3.6. Etapa 5: k-means

O **k-means** agrupa os vetores de 5 dimensões em $K$ grupos. Cada grupo
é um **"texton"**, um tipo elementar de textura. O artigo recomenda usar
$K$ **maior** que o número de regiões esperado (usamos $K = 6$). Assim,
uma textura pode ser dividida em dois ou mais grupos, que são unidos na
etapa seguinte.

O k-means sozinho já dá uma boa segmentação, mas com fronteiras irregulares
e pequenas "ilhas" de classificação errada.

### 3.7. Etapa 6: suavização por mean shift

O **mean shift** (Comaniciu e Meer, 2002) desloca cada ponto, de forma
iterativa, para a média ponderada dos seus vizinhos, até chegar a um
**modo** (máximo local da densidade). Ele é usado aqui de duas formas:

1. **Filtragem espacial:** o vetor de cada pixel é deslocado em direção à
   média dos vetores dos pixels próximos (janela de raio 10), com peso
   gaussiano no espaço de características. Vizinhos de **outra textura**
   ficam longe no espaço de características e quase não pesam. Por isso,
   cada região fica mais homogênea **sem borrar as fronteiras**.
2. **União dos grupos:** um mean shift é iniciado a partir de cada centróide
   do k-means. Centróides que convergem para o mesmo modo representam a
   mesma textura e são unidos. É assim que os 6 grupos do k-means viram,
   por exemplo, as 4 regiões do mosaico 1.

A largura de banda é estimada automaticamente a partir dos dados
(`estimate_bandwidth`, quantil 0,07).

### 3.8. Etapa 7: limiarização local

Perto das fronteiras, a janela dos filtros mistura duas texturas, e a
classificação fica menos precisa. O artigo propõe então uma limiarização
especial: **cada pixel é comparado com o nível de cinza médio de uma janela
$7\times7$ centrada nele**.

Na implementação, para cada pixel de uma faixa estreita em torno das
fronteiras:

1. calcula-se o cinza médio $m(p)$ na janela $7\times7$;
2. calcula-se o cinza médio típico $m_R$ de cada região vizinha;
3. o pixel vai para a região cujo $m_R$ está mais próximo de $m(p)$.

Com duas regiões, isso equivale a um limiar no ponto médio
$(m_A + m_B)/2$.

### 3.9. Etapa 8: pós-processamento e bordas

- Um **filtro de moda** ($9\times9$) dá a cada pixel o rótulo mais frequente
  na vizinhança, alisando contornos serrilhados.
- Regiões com menos de **1% da imagem** são absorvidas pela região vizinha.
- Por fim, os pixels de fronteira entre regiões são pintados de branco sobre
  a imagem original.

---

## 4. Resultados

Os testes usam mosaicos montados com texturas reais do
[VisTex](https://vismod.media.mit.edu/vismod/imagery/VisionTexture/vistex.html)
(MIT Media Lab), a mesma base usada no artigo. Os mosaicos imitam a Fig. 2
do artigo, e cada um tem um mapa de verdade (`*_gt.png`). Com ele medimos a
**acurácia**: cada região encontrada é associada à textura verdadeira
predominante, e conta-se a fração de pixels corretos.

| Imagem | Conteúdo | k-means | Mean shift | **Final** | Regiões |
|---|---|---|---|---|---|
| `mosaico1.png` | palha, pelo, folhas, água | 94,5% | 91,5% | **94,6%** | 4 de 4 |
| `mosaico2.png` | folhas, placa furada, pelo, feijões + círculo de juta | 91,7% | 94,1% | **97,8%** | 5 de 5 |

![Etapas da segmentação no mosaico 1](docs/mosaico1_etapas.png)

O resultado é estável quando os parâmetros variam: com $K$ entre 5 e 10 e
PCA com 4 a 6 componentes, a acurácia final ficou entre 94,6% e 96,1% no
mosaico 1 e entre 97,8% e 98,2% no mosaico 2.

---

## 5. Decisões de implementação

O artigo tem apenas quatro páginas e deixa vários detalhes em aberto. As
escolhas abaixo foram necessárias para o método funcionar e estão
comentadas no código.

| Ponto | Problema encontrado | Solução adotada |
|---|---|---|
| Faixa de frequências do CSA | Em imagens naturais quase toda a energia está perto da frequência zero. Sem restrição, o CSA só achava "picos" com período do tamanho da imagem, e os filtros viravam passa-baixas que não medem textura. | Busca restrita a $0{,}03 \le F \le 0{,}35$ ciclos/pixel (períodos entre ~3 e ~33 pixels). |
| Vazamento espectral | As bordas da imagem (que não é periódica) criam uma "cruz" de energia nos eixos do espectro. | Janela de Hann 2D antes da FFT. |
| Canais repetidos | Picos vizinhos geravam canais quase iguais. | Depois de cada pico, apaga-se do espectro toda a banda coberta por aquele canal. |
| Texturas periódicas dominando | Os picos estreitos da placa furada eram tão fortes que as outras texturas ficavam abaixo do limiar. | O espectro é levemente suavizado (densidade de energia) e o limiar relativo é de 2%. |
| Características ruidosas | A amplitude de um Gabor oscila dentro de uma mesma textura. | Cada amplitude é suavizada por uma gaussiana de desvio $3\sigma$ do canal ("energia local", como em Bovik et al. e Jain & Farrokhnia). Essa foi a mudança com maior efeito: o k-means do mosaico 1 passou de 54% para 95%. |
| Mean shift | O artigo não diz como aplicá-lo ao resultado do k-means. | Filtragem mean shift no domínio espaço-características, seguida de mean shift a partir dos centróides do k-means (seção 3.7). Por desempenho, a janela espacial fica centrada no pixel original. |
| Limiarização | O artigo descreve a ideia em uma frase. | Aplicada só numa faixa em torno das fronteiras (seção 3.8). |

---

## 6. Estrutura do projeto

```
├── main.py                 # Executa o pipeline completo e mostra/salva as figuras
├── csa.py                  # Etapa 1: espectro de potência e detecção de canais (CSA)
├── rb_gabor.py             # Etapas 2-3: RGB→HSI→RB, DRBFT, filtros Gabor, amplitudes
├── segmentation.py         # Etapas 4-8: PCA, k-means, mean shift, limiarização, bordas
├── criar_mosaicos.py       # Monta os mosaicos de teste e os mapas de verdade
├── teste_segmentation.py   # Teste de segmentation.py com características sintéticas
├── requirements.txt
├── docs/                   # Figuras usadas neste README
└── imagens/
    ├── mosaico1.png, mosaico1_gt.png
    ├── mosaico2.png, mosaico2_gt.png
    ├── textura1-3.png      # Texturas isoladas (uma textura só, nada a segmentar)
    ├── lenna.png
    └── vistex/             # Texturas originais do VisTex (512×512)
```

---

## 7. Parâmetros principais

| Arquivo / função | Parâmetro | Padrão | Efeito |
|---|---|---|---|
| `csa.detectar_canais` | `limiar_relativo` | 0,02 | Menor = mais canais |
| | `frequencia_minima` / `maxima` | 0,03 / 0,35 | Faixa de padrões procurados (ciclos/pixel) |
| | `max_canais` | 16 | Limite de canais |
| `rb_gabor.extrair_caracteristicas` | `sigma` | 0,56 / F | Tamanho da janela gaussiana de cada filtro |
| | `suavizacao` | 3,0 | Suavização das amplitudes (0 desliga) |
| `segmentation.segmentar` | `n_componentes` | 5 | Dimensões do PCA (4, 5 ou 6) |
| | `n_clusters` | 6 | K do k-means (maior que o número de texturas) |
| | `raio_espacial` | 10 | Raio da janela do mean shift (pixels) |
| | `quantil_banda` | 0,07 | Maior = menos regiões (texturas parecidas se fundem) |
| | `tamanho_janela` | 7 | Janela da limiarização local |
| | `area_minima` | 1% da imagem | Regiões menores são removidas |

---

## 8. Limitações

- **O método segmenta textura, não objetos.** Em imagens com grandes
  regiões lisas, como a clássica Lena, não há padrões de ondulação
  suficientes. O resultado separa apenas a faixa esquerda, onde estão a
  pena e o cabelo, do resto da imagem. Por isso os testes usam mosaicos de
  texturas.
- **Texturas pouco uniformes**, como as folhas de pinheiro do mosaico 1,
  podem gerar pequenas regiões espúrias.
- **Fronteiras deslocadas:** os filtros têm janelas de até ~20 pixels, então
  a fronteira encontrada pode ficar alguns pixels fora do lugar.
- **A cor entra de forma indireta:** os filtros são passa-faixa, então duas
  regiões **lisas** de cores diferentes produzem quase a mesma resposta.
- **Tempo:** cerca de 10 a 15 s para uma imagem de 512×512 com 16 canais.

---

## 9. Referências

1. W. Hui, W. Xiao-Hui, Z. Yue, Y. Jie. *Color Texture Segmentation Using
   Quaternion-Gabor Filters.* ICIP, 2006.
2. S.-C. Pei, J.-H. Chang, J.-J. Ding. *Commutative reduced biquaternions and
   their Fourier transform for signal and image processing applications.*
   IEEE Trans. Signal Processing, 52(7), 2004.
3. A. C. Bovik, M. Clark, W. S. Geisler. *Multichannel texture analysis using
   localized spatial filters.* IEEE Trans. PAMI, 12(1), 1990.
4. T. N. Tan. *Texture edge detection by modelling visual cortical channels.*
   Pattern Recognition, 28(9), 1995.
5. L. O'Gorman, A. C. Sanderson. *The converging squares algorithm: an
   efficient method for locating peaks in multidimensions.* IEEE Trans. PAMI,
   6(3), 1984.
6. D. Comaniciu, P. Meer. *Mean Shift: A robust approach toward feature space
   analysis.* IEEE Trans. PAMI, 24(5), 2002.
7. A. K. Jain, F. Farrokhnia. *Unsupervised texture segmentation using Gabor
   filters.* Pattern Recognition, 24(12), 1991.
8. VisTex: Vision Texture Database, MIT Media Lab.
   <https://vismod.media.mit.edu/vismod/imagery/VisionTexture/vistex.html>
