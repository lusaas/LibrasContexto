Ideia central, refinada

O objetivo não é só reconhecer sinais em sequência.
O objetivo é mostrar que:

o significado de um sinal não deve ser previsto apenas pela sua forma visual local, mas pela combinação entre o trecho do sinal e o contexto temporal/linguístico da sentença.

Então, em vez de formular o problema como:

v
ı
ˊ
deo
→
glossa
v
ı
ˊ
deo→glossa

você formula como:

segmento do sinal
+
contexto da senten
c
¸
a
→
sentido do sinal
segmento do sinal+contexto da senten
c
¸
	​

a→sentido do sinal

Essa mudança parece pequena, mas conceitualmente é enorme.
Você sai de reconhecimento visual e entra em desambiguação contextual.

Overview da estratégia
Fase 1 — Validar o mecanismo em benchmark contínuo real

Use RWTH-PHOENIX-Weather porque ele é um dos benchmarks mais consolidados de língua de sinais contínua, com vídeos de DGS anotados para reconhecimento/tradução, e foi construído justamente para pesquisa em modelagem sequencial. O corpus tem versões clássicas para reconhecimento e tradução contínua, incluindo a 2014T, amplamente usada na literatura.

A vantagem aqui não é a língua em si.
A vantagem é que ele já resolve vários problemas chatos para você:

sentenças contínuas em vídeo

alinhamentos e glossas

benchmark conhecido

comparação com pipelines já estudados

ambiente experimental reproduzível

Além disso, já existe trabalho recente usando um subconjunto do PHOENIX especificamente para sense disambiguation em língua de sinais, focando em homônimos e no papel de partes do corpo como mãos e face. Isso é importante porque valida que sua hipótese de pesquisa é legítima e atual.

Fase 2 — Portar a formulação para Libras

Depois que o mecanismo estiver provado em PHOENIX, você não “porta um modelo qualquer”; você porta a hipótese experimental:

mesmo sinal-alvo

contextos diferentes

sentidos diferentes

comparação entre modelo local e modelo contextual

Isso reduz muito o risco.
Em Libras, o desafio maior não é só arquitetura; é dataset e curadoria de ambiguidades. Então faz sentido usar PHOENIX primeiro para validar a estrutura do experimento e só depois adaptar para um microdataset em Libras.

O que exatamente você quer provar

Você quer provar uma afirmação bem específica:

Hipótese

Um modelo que observa o sinal isolado terá dificuldade em decidir entre sentidos possíveis.
Um modelo que observa o sinal + contexto da sentença terá desempenho melhor.

Isso é melhor do que tentar provar algo genérico como “transformers entendem contexto em Libras”.

A sua tese vira:

existe ambiguidade semântica em sinais

a forma visual local não basta

o contexto resolve parte da ambiguidade

um modelo pode aprender isso

Como transformar PHOENIX em um experimento de desambiguação

O pulo do gato é: você não precisa usar o benchmark inteiro do jeito tradicional.

Em vez de treinar só gloss recognition contínuo, você cria uma tarefa derivada:

Nova tarefa

Para cada exemplo:

você escolhe um sinal-alvo

marca o intervalo temporal dele

associa um sentido contextual

entrega ao modelo a sentença inteira ou uma janela contextual

Saída:

qual sentido aquele sinal tem naquela sentença

Ou seja, você converte parte do corpus em um problema de token-level sense classification.

Como selecionar os casos

Você pode construir um subconjunto com:

sinais potencialmente ambíguos

sinais que apareçam em múltiplos contextos

contextos contrastivos

preferência por exemplos onde a distinção semântica dependa de vizinhos, mouthings ou expressões faciais

No trabalho recente de sign language sense disambiguation, os autores usaram 266 sentenças do PHOENIX com anotação de mãos e face para testar justamente a hipótese de que diferentes representações corporais ajudam na desambiguação. Isso é muito alinhado com a sua meta.

Formulação experimental mais forte
Baseline A — sinal isolado

Entrada:

apenas o recorte temporal do sinal-alvo

Saída:

sentido do sinal

Isso mede o quanto a forma visual local resolve sozinha.

Baseline B — contexto sem marcação de alvo

Entrada:

sentença inteira

Saída:

sentido

Isso testa se o modelo aprende correlações globais, mas pode ficar difuso.

Modelo principal — sinal + contexto + marcador do alvo

Entrada:

sentença inteira

posição temporal do sinal-alvo

opcionalmente um embedding binário “aqui está o alvo”

Saída:

sentido do sinal

Esse é o desenho mais limpo.

A arquitetura que faz mais sentido

Eu não faria tradução fim a fim nesse estágio.
Eu faria uma arquitetura explícita para desambiguação.

Arquitetura sugerida
1. Encoder visual temporal

Recebe a sequência de frames ou features do vídeo e gera embeddings temporais.

Pode ser:

I3D leve

Video Swin

TimeSformer

ou, para protótipo, backbone 2D por frame + BiLSTM

2. Encoder do segmento-alvo

Extrai uma representação específica do sinal-alvo:

pooling do intervalo temporal anotado

ou attention centrada no segmento

3. Encoder de contexto

Modela os sinais antes e depois:

BiLSTM

Transformer temporal

TCN

4. Fusão

Concatena:

embedding do alvo

embedding do contexto esquerdo

embedding do contexto direito

opcionalmente embedding de face/mão

5. Classificador semântico

Prediz o sentido contextual.

Por que isso é melhor do que gloss recognition puro

Porque gloss recognition puro responde:

“qual sequência foi sinalizada?”

Mas o seu objetivo é:

“qual interpretação este sinal recebe nesta sentença?”

Mesmo que a glossa seja a mesma, o sentido pode mudar.
Então sua variável alvo não deve ser só glossa; deve ser glossa + classe semântica, ou diretamente uma label de sentido.

A versão ainda melhor da ideia: multitarefa

Se quiser deixar a proposta mais elegante, use duas saídas:

Saída 1

Reconhecimento do sinal/glossa

Saída 2

Desambiguação do sentido

Assim o modelo aprende a separar:

forma do sinal

função semântica contextual

Em símbolos:

ℎ
𝑣
𝑖
𝑑
𝑒
𝑜
→
{
𝑔
^
=
glossa


𝑠
^
=
sentido
h
video
	​

→{
g
^
	​

=glossa
s
^
=sentido
	​


Isso costuma ser melhor do que pedir só a classe semântica, porque evita que a rede ignore a estrutura visual do sinal.

O que observar no contexto

Para o seu objetivo, “contexto” não é só sequência de sinais vizinhos.

Você quer capturar pelo menos quatro tipos de pista:

1. Contexto lexical

Os sinais antes e depois do alvo.

2. Contexto sintático

Estrutura da frase e papel do sinal.

3. Contexto não manual

Face, boca, sobrancelha, tronco, inclinação, negação, interrogatividade.

4. Contexto discursivo/local

Tema da sentença ou padrão recorrente do enunciado.

O trabalho sobre PHOENIX e sense disambiguation é interessante justamente porque explora a contribuição de diferentes regiões corporais, como mãos e face, para melhorar a interpretação.

O melhor desenho científico para convencer
Pergunta de pesquisa

Quanto o contexto temporal e não manual melhora a desambiguação do mesmo sinal em sentenças contínuas?

Experimentos

sem contexto

com contexto

com contexto + face

com contexto + face + mãos destacadas

multitarefa glossa + sentido

Métricas

accuracy

macro-F1

matriz de confusão entre sentidos

desempenho por item ambíguo

Ablações

remover face

remover contexto à esquerda

remover contexto à direita

remover marcador temporal do alvo

Essas ablações contam uma história muito boa:
não só “funciona”, mas por que funciona.

Como isso porta para Libras de forma inteligente

Depois da validação em PHOENIX, você monta em Libras um subconjunto mínimo inspirado na mesma formulação:

Em vez de tentar dataset grande

Monte:

2 a 5 sinais ambíguos

2 sentidos por sinal

algumas frases por sentido

segmentação temporal do alvo

anotação de sentido

A chave é manter a mesma pergunta experimental

Você não precisa replicar PHOENIX inteiro em Libras.
Você só precisa replicar a estrutura:

sinal local ambíguo

contexto contrastivo

rótulo semântico

Assim você transforma PHOENIX em prova metodológica e Libras em prova de aplicabilidade.

O ganho real dessa estratégia

Essa versão melhorada da ideia te dá quatro coisas ao mesmo tempo:

1. Baixo risco

Você começa num benchmark onde contexto contínuo já é realidade.

2. Clareza científica

Seu problema fica formalmente definido como desambiguação contextual.

3. Facilidade de argumentação

Você mostra:

baseline sem contexto falha

modelo com contexto melhora

logo o contexto importa

4. Ponte natural para Libras

Você não depende de encontrar um dataset perfeito pronto.

Em resumo

A ideia refinada fica assim:

Objetivo

Demonstrar que o mesmo sinal pode assumir sentidos diferentes e que essa diferença pode ser aprendida por um modelo quando ele observa o contexto da sentença, não apenas o gesto local.

Estratégia

usar RWTH-PHOENIX-Weather como ambiente controlado de validação em língua de sinais contínua;

derivar uma tarefa de desambiguação de sentido no nível do sinal-alvo;

comparar modelo sem contexto vs modelo com contexto;

explorar o papel de mãos, face e contexto temporal;

transferir a mesma formulação para um microdataset em Libras.

Mensagem científica

Não basta reconhecer “qual sinal foi feito”.
É preciso inferir o que aquele sinal quer dizer naquela frase.

Essa é uma proposta muito mais forte, porque aproxima o sistema de linguagem de verdade, e não só de classificação de movimento.

Posso te entregar o próximo passo já fechado como um mini-projeto: objetivo, hipótese, metodologia, arquitetura, dataset e cronograma do protótipo.

Me envie novamente com detalhes técnicos rigorosos sob toda pipeline, cubra todo conteudo.
Pensou por 7s

A melhor versão técnica dessa ideia é tratá-la como desambiguação semântica contextual em língua de sinais contínua, com uma pipeline em duas fases:

validar o mecanismo de contexto em um benchmark contínuo maduro, como o RWTH-PHOENIX-Weather 2014T, que foi criado para reconhecimento e tradução contínuos de DGS e tem infraestrutura experimental consolidada;

portar a formulação para um microdataset em Libras, onde você controla explicitamente os casos em que “o mesmo sinal” muda de interpretação conforme a frase.

A razão de começar por PHOENIX não é linguística; é metodológica. O corpus já oferece vídeo contínuo, segmentação e anotação em gloss, além de ser amplamente usado como benchmark. Isso reduz o risco experimental e permite que você isole a pergunta certa: quanto do significado de um sinal depende do contexto temporal e não manual da sentença?

Há um detalhe conceitual importante: corpora como PHOENIX costumam usar ID-gloss, isto é, uma anotação mais estável da forma lexical do sinal, independentemente do significado específico no contexto. Isso é ótimo para reconhecimento de forma, mas insuficiente para o seu objetivo, porque o seu problema não é apenas “qual sinal apareceu”, e sim “o que esse sinal quer dizer nesta sentença”. Essa distinção entre forma e sentido já é explicitada na literatura de reconhecimento contínuo em língua de sinais.

1) Formulação rigorosa do problema

A formulação padrão de SLR costuma ser algo como:

𝑉
→
𝐺
V→G

onde 
𝑉
V é o vídeo e 
𝐺
G é a sequência de glossas.

Para o seu objetivo, isso precisa ser refinado para:

(
𝑉
,
𝑎
,
𝑏
)
→
𝑦
(V,a,b)→y

onde:

𝑉
=
(
𝑓
1
,
…
,
𝑓
𝑇
)
V=(f
1
	​

,…,f
T
	​

) é a sentença em vídeo;

[
𝑎
,
𝑏
]
[a,b] é o intervalo temporal do sinal-alvo;

𝑦
y é o sentido contextual daquele sinal.

Mais explicitamente, você quer modelar:

𝑃
(
𝑦
∣
𝑉
,
[
𝑎
,
𝑏
]
)
P(y∣V,[a,b])

e comparar com o caso reduzido:

𝑃
(
𝑦
∣
𝑉
𝑎
:
𝑏
)
P(y∣V
a:b
	​

)

onde 
𝑉
𝑎
:
𝑏
V
a:b
	​

 é apenas o recorte local do sinal.
Se o modelo contextual supera o modelo local, você demonstra exatamente a hipótese de trabalho: a forma visual local não basta para resolver a ambiguidade.

Uma versão ainda mais forte é multitarefa:

(
𝑉
,
[
𝑎
,
𝑏
]
)
→
(
𝑔
^
,
𝑦
^
)
(V,[a,b])→(
g
^
	​

,
y
^
	​

)

em que:

𝑔
^
g
^
	​

 = identidade lexical / glossa / classe do sinal;

𝑦
^
y
^
	​

 = sentido contextual.

Essa formulação força a rede a separar:

representação da forma;

representação do significado contextual.

2) Objetivo científico exato

O objetivo não deve ser descrito como “reconhecer Libras” nem “traduzir sinais”.
O objetivo correto é:

demonstrar que um modelo consegue aprender a desambiguar semanticamente um sinal-alvo quando observa o contexto temporal e não manual da sentença, e que esse desempenho supera o uso do sinal isolado.

Isso te coloca mais perto de:

lexical sense disambiguation,

token classification contextual,

multimodal sequence modeling,

do que de mera classificação de ação.

3) Por que RWTH-PHOENIX-Weather faz sentido como fase 1

O RWTH-PHOENIX-Weather 2014T é um benchmark consolidado para reconhecimento e tradução contínua em DGS, distribuído em escala de dezenas de gigabytes. A documentação oficial do 2014T o descreve como corpus paralelo de DGS–alemão voltado a reconhecimento/tradução contínuos.

As versões clássicas do corpus têm estatísticas suficientemente grandes para modelagem sequencial. A extensão de 2014 reporta 6.861 sentenças em DGS, 75.107 glossas corridas e 1.558 glossas distintas.

Além disso, há um trabalho específico de Sign Language Sense Disambiguation que usa PHOENIX e relata um subconjunto com 266 sentenças em que posição de face e mãos foi anotada, justamente para testar o impacto de diferentes representações corporais na desambiguação. Isso é extremamente alinhado com a sua tese, porque mostra que:

a pergunta é atual e legítima;

face e mãos podem ser tratadas como fontes separadas de evidência semântica.

4) Transformando PHOENIX em benchmark de desambiguação

Você não deve usar o benchmark “como está”, no formato clássico de CSLR/SLT.
Você deve derivar uma nova tarefa em cima dele.

4.1 Unidade de análise

A unidade experimental passa a ser um token sinalizado com contexto, não a sentença inteira.

Cada amostra deve conter:

vídeo da sentença 
𝑉
V;

índice ou segmento do sinal-alvo 
[
𝑎
,
𝑏
]
[a,b];

rótulo lexical do sinal 
𝑔
g;

rótulo semântico contextual 
𝑦
y.

Formato sugerido:

sample_id
video_path
start_frame
end_frame
target_gloss
sense_label
sentence_id
signer_id
split
4.2 Construção dos rótulos de sentido

Como PHOENIX foi desenhado para gloss, não para sentido fino, você precisa construir ou adaptar rótulos semânticos. Há três caminhos:

Caminho A — classes binárias por item ambíguo
Para cada sinal-alvo ambíguo, criar classes do tipo:

gloss X / sentido 1

gloss X / sentido 2

É o mais simples e melhor para protótipo.

Caminho B — supersenses ou macro-sentidos
Mapear sentidos finos para grupos semânticos maiores.
Mais robusto se houver poucos exemplos por sentido.

Caminho C — sentido induzido por contraste contextual
Se a gloss for estável mas o papel semântico variar, você pode anotar contrastes diretamente com base no contexto.

Na prática, para um protótipo rigoroso, o melhor é Caminho A.

4.3 Seleção do subconjunto

Você não quer o corpus inteiro. Você quer um subconjunto cirúrgico com:

sinais que apareçam várias vezes;

contextos contrastivos;

chance razoável de polissemia/homonímia;

boa visibilidade de face e mãos;

variabilidade suficiente de sentença, mas não de ruído.

Critérios técnicos:

frequência mínima por sinal-alvo: por exemplo, 
𝑛
≥
20
n≥20 ocorrências;

pelo menos 2 contextos semânticos bem distinguíveis;

duração do segmento não muito curta;

taxa baixa de oclusão de mãos;

distribuição entre treino/validação/teste sem vazamento por sentença.

5) Pipeline completa
5.1 Aquisição e organização dos dados

Entrada:

vídeos contínuos do benchmark;

anotações temporais e gloss;

metadados de sentença.

Saída:

dataset derivado para token-level disambiguation.

Etapas:

baixar e estruturar o PHOENIX 2014T;

parsear anotações de gloss e intervalos temporais;

selecionar um conjunto de sinais-alvo candidatos;

criar um dicionário de sentidos por sinal;

montar instâncias 
(
𝑉
,
[
𝑎
,
𝑏
]
,
𝑔
,
𝑦
)
(V,[a,b],g,y).

5.2 Pré-processamento visual

Você precisa separar forma local e contexto global.

5.2.1 Recorte espacial

Aplicar detecção/recorte do signer ou usar bounding box global do tronco superior, padronizando:

resolução fixa, ex. 
224
×
224
224×224;

normalização de aspecto;

fundo mantido se ele trouxer pouco ruído.

5.2.2 Sincronização temporal

Converter vídeos para FPS constante.
Exemplos:

25 fps original;

ou subamostragem para 12.5 fps, se necessário.

5.2.3 Segmentação do alvo

Para cada instância:

recorte do intervalo do alvo 
𝑉
𝑎
:
𝑏
V
a:b
	​

;

janela contextual 
𝑉
𝑎
−
𝑘
:
𝑏
+
𝑘
V
a−k:b+k
	​

;

sentença completa 
𝑉
1
:
𝑇
V
1:T
	​

, se o modelo suportar.

Uma forma prática:

𝑘
k em frames ou em segundos;

janelas assimétricas podem ser úteis, porque o contexto à direita pode contribuir mais ou menos que o contexto à esquerda, dependendo da estrutura da frase.

5.3 Extração de sinais não manuais e keypoints

Para o seu objetivo, isso é especialmente importante.
Você deve tratar o vídeo como multimodal:

RGB: aparência, movimento global, coarticulação;

mãos: configuração, orientação, trajetória;

face: mouthings, sobrancelhas, expressões;

pose corporal: tronco, ombros, inclinação.

Pipeline sugerida:

detecção de pose/face/mãos por frame;

extração de landmarks 2D ou 3D;

interpolação de frames perdidos;

normalização geométrica por tronco/ombros;

derivação de features cinemáticas:

velocidade;

aceleração;

ângulos;

distâncias relativas mão-face, mão-tronco etc.

A existência de estudos recentes que destacam explicitamente a importância de representações por partes do corpo, incluindo mãos e face, reforça essa escolha arquitetural.

5.4 Representação das entradas

A forma mais robusta é ter dois ou três streams.

Stream 1 — visual RGB

Entrada:

𝑋
𝑟
𝑔
𝑏
∈
𝑅
𝑇
×
𝐻
×
𝑊
×
𝐶
X
rgb
∈R
T×H×W×C
Stream 2 — skeleton/landmarks

Entrada:

𝑋
𝑝
𝑜
𝑠
𝑒
∈
𝑅
𝑇
×
𝐽
×
𝐷
X
pose
∈R
T×J×D

onde:

𝐽
J = número de juntas/landmarks,

𝐷
∈
{
2
,
3
}
D∈{2,3}.

Stream 3 — máscara do alvo

Um vetor temporal binário:

𝑚
𝑡
=
1
 se 
𝑡
∈
[
𝑎
,
𝑏
]
,
0
 
caso contr
a
ˊ
rio
m
t
	​

=1 se t∈[a,b],0 caso contr
a
ˊ
rio

Esse vetor pode ser embutido como embedding adicional no encoder temporal, para informar explicitamente onde está o sinal a ser interpretado.

6) Arquitetura recomendada
6.1 Arquitetura mínima viável

Para um protótipo rigoroso e implementável:

backbone 2D por frame para RGB;

encoder temporal;

branch de keypoints;

fusão multimodal;

head multitarefa.

6.2 Detalhamento
6.2.1 Encoder RGB

Backbone por frame, por exemplo:

ResNet-18/34 congelada parcial;

ou encoder visual leve pré-treinado.

Saída por frame:

ℎ
𝑡
𝑟
𝑔
𝑏
∈
𝑅
𝑑
𝑟
h
t
rgb
	​

∈R
d
r
	​


Forma a sequência:

𝐻
𝑟
𝑔
𝑏
=
(
ℎ
1
𝑟
𝑔
𝑏
,
…
,
ℎ
𝑇
𝑟
𝑔
𝑏
)
H
rgb
=(h
1
rgb
	​

,…,h
T
rgb
	​

)
6.2.2 Encoder de pose

Um pequeno MLP por frame ou um ST-GCN/Transformer leve sobre landmarks:

ℎ
𝑡
𝑝
𝑜
𝑠
𝑒
=
𝜙
(
𝑥
𝑡
𝑝
𝑜
𝑠
𝑒
)
h
t
pose
	​

=ϕ(x
t
pose
	​

)

ou sequência:

𝐻
𝑝
𝑜
𝑠
𝑒
=
(
ℎ
1
𝑝
𝑜
𝑠
𝑒
,
…
,
ℎ
𝑇
𝑝
𝑜
𝑠
𝑒
)
H
pose
=(h
1
pose
	​

,…,h
T
pose
	​

)
6.2.3 Fusão inicial

Concatenação ou soma projetada:

𝑧
𝑡
=
𝑊
𝑟
ℎ
𝑡
𝑟
𝑔
𝑏
+
𝑊
𝑝
ℎ
𝑡
𝑝
𝑜
𝑠
𝑒
+
𝑊
𝑚
𝑒
(
𝑚
𝑡
)
z
t
	​

=W
r
	​

h
t
rgb
	​

+W
p
	​

h
t
pose
	​

+W
m
	​

e(m
t
	​

)

com 
𝑒
(
𝑚
𝑡
)
e(m
t
	​

) sendo o embedding da máscara do alvo.

6.2.4 Encoder contextual

Um BiLSTM, TCN ou Transformer temporal recebe 
(
𝑧
1
,
…
,
𝑧
𝑇
)
(z
1
	​

,…,z
T
	​

) e produz:

𝑐
𝑡
=
ContextEncoder
(
𝑧
1
,
…
,
𝑧
𝑇
)
c
t
	​

=ContextEncoder(z
1
	​

,…,z
T
	​

)

Esse componente modela:

coarticulação,

dependências esquerda-direita,

contexto sentencial.

6.2.5 Pooling orientado ao alvo

Em vez de usar pooling global, você deve extrair representações separadas:

ℎ
𝑡
𝑎
𝑟
𝑔
𝑒
𝑡
=
Pool
(
𝑐
𝑎
,
…
,
𝑐
𝑏
)
h
target
	​

=Pool(c
a
	​

,…,c
b
	​

)
ℎ
𝑙
𝑒
𝑓
𝑡
=
Pool
(
𝑐
1
,
…
,
𝑐
𝑎
−
1
)
h
left
	​

=Pool(c
1
	​

,…,c
a−1
	​

)
ℎ
𝑟
𝑖
𝑔
ℎ
𝑡
=
Pool
(
𝑐
𝑏
+
1
,
…
,
𝑐
𝑇
)
h
right
	​

=Pool(c
b+1
	​

,…,c
T
	​

)

Depois:

ℎ
=
[
ℎ
𝑙
𝑒
𝑓
𝑡
;
ℎ
𝑡
𝑎
𝑟
𝑔
𝑒
𝑡
;
ℎ
𝑟
𝑖
𝑔
ℎ
𝑡
]
h=[h
left
	​

;h
target
	​

;h
right
	​

]

Isso é tecnicamente melhor do que deixar a rede “descobrir” sozinha onde está o alvo.

6.2.6 Cross-attention opcional

Uma versão melhor:

usar 
ℎ
𝑡
𝑎
𝑟
𝑔
𝑒
𝑡
h
target
	​

 como query;

usar toda a sequência 
𝑐
1
:
𝑇
c
1:T
	​

 como keys/values.

ℎ
𝑐
𝑡
𝑥
=
Attention
(
𝑄
=
ℎ
𝑡
𝑎
𝑟
𝑔
𝑒
𝑡
,
𝐾
=
𝑐
1
:
𝑇
,
𝑉
=
𝑐
1
:
𝑇
)
h
ctx
	​

=Attention(Q=h
target
	​

,K=c
1:T
	​

,V=c
1:T
	​

)

Representação final:

𝑢
=
[
ℎ
𝑡
𝑎
𝑟
𝑔
𝑒
𝑡
;
ℎ
𝑐
𝑡
𝑥
]
u=[h
target
	​

;h
ctx
	​

]

Isso implementa diretamente a ideia de “interpretar o sinal local consultando o resto da sentença”.

6.2.7 Heads de saída

Head lexical

𝑔
^
=
softmax
(
𝑊
𝑔
𝑢
+
𝑏
𝑔
)
g
^
	​

=softmax(W
g
	​

u+b
g
	​

)

Head semântico

𝑦
^
=
softmax
(
𝑊
𝑦
𝑢
+
𝑏
𝑦
)
y
^
	​

=softmax(W
y
	​

u+b
y
	​

)
7) Função de perda
7.1 Multitarefa supervisionada
𝐿
=
𝜆
𝑔
𝐿
𝑔
𝑙
𝑜
𝑠
𝑠
+
𝜆
𝑦
𝐿
𝑠
𝑒
𝑛
𝑠
𝑒
L=λ
g
	​

L
gloss
	​

+λ
y
	​

L
sense
	​


onde:

𝐿
𝑔
𝑙
𝑜
𝑠
𝑠
L
gloss
	​

: cross-entropy para a identidade do sinal;

𝐿
𝑠
𝑒
𝑛
𝑠
𝑒
L
sense
	​

: cross-entropy para o sentido contextual.

Se houver desbalanceamento:

usar class weights;

ou focal loss para 
𝐿
𝑠
𝑒
𝑛
𝑠
𝑒
L
sense
	​

.

7.2 Regularização contrastiva

Para realmente forçar separação entre “mesma forma, sentidos diferentes”, vale acrescentar uma perda contrastiva.

Desejo:

exemplos do mesmo sentido → embeddings próximos;

mesmo sinal com sentidos diferentes → embeddings afastados.

Exemplo de triplet loss:

𝐿
𝑡
𝑟
𝑖
𝑝
𝑙
𝑒
𝑡
=
max
⁡
(
0
,
𝑑
(
𝑢
𝑎
,
𝑢
𝑝
)
−
𝑑
(
𝑢
𝑎
,
𝑢
𝑛
)
+
𝛼
)
L
triplet
	​

=max(0,d(u
a
	​

,u
p
	​

)−d(u
a
	​

,u
n
	​

)+α)

onde:

âncora 
𝑢
𝑎
u
a
	​

: uma ocorrência do sinal;

positivo 
𝑢
𝑝
u
p
	​

: mesmo sentido;

negativo 
𝑢
𝑛
u
n
	​

: mesmo sinal, sentido diferente.

Função total:

𝐿
𝑡
𝑜
𝑡
𝑎
𝑙
=
𝜆
𝑔
𝐿
𝑔
𝑙
𝑜
𝑠
𝑠
+
𝜆
𝑦
𝐿
𝑠
𝑒
𝑛
𝑠
𝑒
+
𝜆
𝑐
𝐿
𝑡
𝑟
𝑖
𝑝
𝑙
𝑒
𝑡
L
total
	​

=λ
g
	​

L
gloss
	​

+λ
y
	​

L
sense
	​

+λ
c
	​

L
triplet
	​


Essa é uma peça muito forte para o seu caso.

8) Baselines obrigatórios

Você precisa de baselines que “contem a história”.

Baseline 1 — local only

Entrada: apenas 
𝑉
𝑎
:
𝑏
V
a:b
	​


Saída: sentido 
𝑦
y

Isso mede o teto sem contexto.

Baseline 2 — contexto sem marcação do alvo

Entrada: sentença inteira 
𝑉
V
Saída: sentido 
𝑦
y

Serve para mostrar que só jogar a sentença inteira não basta; o modelo precisa saber qual token interpretar.

Baseline 3 — alvo + contexto explícito

Entrada: 
𝑉
V, máscara temporal do alvo, eventualmente pose/face
Saída: 
𝑦
y

Esse é o modelo principal.

Baseline 4 — sem face

Ablar face e boca.

Baseline 5 — sem mãos destacadas

Ablar stream de mãos/landmarks.

Baseline 6 — apenas esquerda / apenas direita

Mede a contribuição do contexto anterior e posterior.

9) Protocolo de treino
9.1 Split

O split precisa evitar vazamento semântico superficial.

Você deve garantir:

separação por sentença;

idealmente separação por template/contexto;

e, se houver múltiplos signers, separação por signer quando possível.

No PHOENIX, como a configuração é mais fixa, o risco maior é memorizar padrões sentenciais; no microdataset de Libras, o risco maior é memorizar signer/fundo.

9.2 Balanceamento

Para cada sinal ambíguo, manter distribuição comparável entre sentidos.
Se um sentido dominar, o modelo pode “resolver” por prior.

9.3 Augmentations

Usar augmentations com cuidado, para não destruir pistas semânticas:

Pode usar:

crop suave;

jitter espacial leve;

blur leve;

mask temporal curta;

dropout de landmarks.

Evitar:

flips horizontais sem controle, porque podem alterar lateralidade;

recortes agressivos que removam face;

warping temporal forte que distorça dinâmica do sinal.

9.4 Otimização

AdamW;

warmup curto;

early stopping por macro-F1 de sentido;

scheduler cosine ou plateau.

Exemplo de prioridades:

monitorar 
F1
𝑠
𝑒
𝑛
𝑠
𝑒
F1
sense
	​

, não só loss;

usar validação estratificada por sinal-alvo.

10) Métricas corretas

Não use só acurácia global.

Você precisa reportar:

macro-F1 para sentidos;

accuracy por item ambíguo;

matriz de confusão entre sentidos do mesmo sinal;

performance gap entre local-only e contextual;

ablação por modalidade.

Se quiser rigor adicional:

calibration error;

AUROC binário por sinal, quando houver 2 sentidos;

bootstrap confidence intervals.

A métrica principal deveria ser algo como:

Δ
𝐹
1
=
𝐹
1
𝑐
𝑜
𝑛
𝑡
𝑒
𝑥
𝑡
𝑢
𝑎
𝑙
−
𝐹
1
𝑙
𝑜
𝑐
𝑎
𝑙
ΔF1=F1
contextual
	​

−F1
local
	​


porque essa diferença mede diretamente o ganho trazido pelo contexto.

11) Interpretação e explicabilidade

Como sua hipótese é contextual, explicabilidade é valiosa.

11.1 Atenção temporal

Inspecionar pesos de atenção para ver se o modelo consulta sinais vizinhos relevantes.

11.2 Grad-CAM / saliency

No stream RGB, verificar se:

no alvo, a atenção vai para mãos;

fora do alvo, a atenção vai para face/boca ou vizinhos relevantes.

11.3 Ablation maps

Zerar sistematicamente:

face,

mãos,

contexto esquerdo,

contexto direito.

Medir a queda em F1.
Isso te dá uma interpretação causal fraca, mas útil.

12) Principais riscos metodológicos
12.1 Aprender atalho contextual espúrio

O modelo pode não aprender “sentido”; pode aprender que certa sentença inteira quase sempre corresponde a um rótulo.

Mitigação:

usar templates contrastivos;

hard negatives;

avaliação por contextos inéditos.

12.2 Dependência de ID-gloss

Como PHOENIX foi concebido com glossas estáveis, pode haver pouca variação semântica explícita no rótulo original. Por isso, a curadoria do subconjunto e dos rótulos de sentido é central.

12.3 Overfitting ao benchmark

PHOENIX é excelente para validar a mecânica, mas não substitui a prova em Libras.
Ele valida o método, não a cobertura linguística do seu caso final.

13) Como portar para Libras de forma correta

Depois de validar em PHOENIX, você mantém a mesma estrutura matemática e experimental.

13.1 Dados de apoio em Libras

O V-LIBRASIL oferece 1.364 termos e 4.089 vídeos, produzidos por 3 articuladores. Isso é útil para bootstrap visual do sinal e seleção de candidatos, mas ele é de sinais isolados, não de contexto contínuo.

Também existem recursos textuais como o VLibrasBD, desenhado para pares BP–Libras gloss, que podem ajudar na escolha de contextos e contrastes semânticos, embora não sejam vídeo.

13.2 Estratégia correta

Você não tenta “reproduzir PHOENIX em Libras”.
Você monta um microdataset controlado com:

2–5 sinais ambíguos;

2 sentidos por sinal;

10–30 exemplos por sentido;

frases curtas contrastivas;

segmentação temporal do alvo;

gravação com face e mãos bem visíveis.

Formato de amostra igual ao de PHOENIX derivado:

(
𝑉
,
[
𝑎
,
𝑏
]
,
𝑔
,
𝑦
)
(V,[a,b],g,y)
13.3 Por que isso funciona

A fase PHOENIX prova:

que a arquitetura contextualiza;

que o uso de face/mãos é útil;

que o alvo anotado ajuda.

A fase Libras prova:

que a mesma formulação é aplicável ao seu domínio real.

14) Pipeline completa, ponta a ponta

A pipeline mais rigorosa fica assim:

Etapa A — definição formal

definir lista de sinais-alvo ambíguos;

definir inventário de sentidos por sinal;

definir tarefa token-level contextual.

Etapa B — engenharia do dataset

coletar/analisar benchmark contínuo;

extrair ocorrências do alvo;

construir rótulo de sentido;

balancear sentidos.

Etapa C — pré-processamento

padronizar FPS;

recortar signer;

extrair face/mãos/pose;

normalizar landmarks;

construir máscara temporal do alvo.

Etapa D — representação

stream RGB;

stream pose/landmarks;

embedding da máscara temporal.

Etapa E — modelagem

encoder visual;

encoder temporal;

pooling do alvo;

pooling do contexto;

cross-attention alvo↔contexto;

head multitarefa.

Etapa F — treino

losses supervisionadas;

loss contrastiva opcional;

regularização e early stopping;

validação estratificada.

Etapa G — avaliação

local vs contextual;

com vs sem face;

com vs sem pose;

matrizes de confusão;

ganho absoluto e relativo.

Etapa H — transferência para Libras

recriar a mesma tarefa em microdataset;

manter arquitetura;

ajustar hiperparâmetros;

comparar novamente local vs contextual.

15) Resultado esperado

Se a hipótese estiver correta, você deve observar algo assim:

modelo local confunde sentidos do mesmo sinal;

modelo contextual melhora de forma consistente;

remover face ou mãos reduz desempenho;

a atenção temporal consulta vizinhos relevantes;

a multitarefa ajuda a manter separação entre forma e sentido.

Em outras palavras, o sistema passa a aprender algo mais próximo de:

“este token sinalizado significa X porque aparece nesse contexto”

e não apenas:

“esse movimento parece com a glossa G”.

16) O que eu recomendo como desenho final do projeto

Eu estruturaria assim:

Título técnico

Desambiguação Semântica Contextual de Sinais em Vídeo por Modelagem Multimodal Temporal

Hipótese

A interpretação de um sinal-alvo é melhor prevista a partir da combinação entre:

forma visual local;

contexto temporal da sentença;

pistas não manuais.

Método

derivar tarefa token-level sobre PHOENIX;

treinar modelo multitarefa com RGB + landmarks + máscara do alvo;

comparar contra baselines locais;

transferir para microdataset controlado em Libras.

Contribuição

redefinir o problema de “mesmo sinal, sentidos diferentes” como sense disambiguation contextual;

propor pipeline multimodal explícita para isso;

mostrar ponte entre benchmark contínuo maduro e protótipo em Libras.

17) Resumo executivo

A versão tecnicamente correta da sua ideia é:

usar RWTH-PHOENIX-Weather como ambiente controlado de validação de contexto em língua de sinais contínua;

transformar o benchmark de gloss recognition em uma tarefa de desambiguação semântica por token;

construir uma arquitetura que separe explicitamente:

sinal-alvo,

contexto à esquerda/direita,

face/mãos,

forma lexical e sentido contextual;

medir o ganho de contexto contra baselines sem contexto;

depois portar exatamente a mesma formulação para Libras com um microdataset controlado, apoiando-se em recursos como V-LIBRASIL para bootstrap visual e corpora textuais em gloss para desenhar contrastes semânticos.