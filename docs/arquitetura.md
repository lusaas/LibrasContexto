# Arquitetura da Pipeline

Este documento descreve a pipeline efetivamente utilizada no projeto, com foco no experimento executado sobre o `RWTH-PHOENIX-Weather 2014T`.

## 1. Objetivo operacional

A pipeline foi desenhada para resolver o problema:

`(video continuo, intervalo temporal do sinal-alvo, contexto da sentenca) -> (glossa, sentido contextual)`

Na pratica, isso foi implementado como uma tarefa token-level de classificacao multitarefa:

- cabeca 1: predicao da `glossa`;
- cabeca 2: predicao do `sentido contextual`.

## 2. Dataset base utilizado

Dataset usado:

- `RWTH-PHOENIX-Weather 2014T`

Arquivos principais baixados:

- `data/downloads/phoenix-2014-T.v3.tar.gz`
- `data/downloads/alignments/phoenix2014T-multi-stream-alignments.tar.gz`

Extracoes usadas:

- `data/raw/phoenix-2014T/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/...`
- `data/raw/phoenix-2014T-alignments/phoenix2014T-multi-stream-alignments/...`

Informacao oficial aproveitada do corpus:

- anotacoes `annotations/manual/*.corpus.csv`;
- alinhamentos por frame `*.framealignment`;
- mapa de glossas `stream-0.gloss-output.map`;
- frames RGB em `features/fullFrame-210x260px/{train,dev,test}/...`.

## 3. Manifesto token-level

Etapa:

- `src/salembohm/cli/import_phoenix2014t.py`
- `src/salembohm/data/phoenix.py`

Fluxo:

1. Ler os `corpus.csv` oficiais.
2. Ler os alinhamentos frame-level.
3. Colapsar sequencias contiguas da mesma glossa em segmentos `(start_frame, end_frame, gloss)`.
4. Criar um `SampleRecord` por token.

Campos centrais do manifesto:

- `sample_id`
- `split`
- `sentence_id`
- `target_gloss`
- `sense_label`
- `start_frame`
- `end_frame`
- `num_frames`
- `fps`
- `signer_id`
- `context_template`
- `frame_dir_path`
- `metadata`

Manifesto bruto gerado:

- `data/phoenix2014t_tokens.jsonl`

Resumo do manifesto bruto:

- `62497` tokens
- `8228` sentencas
- `1192` glossas

## 4. Camada de sentido utilizada

O PHOENIX oficial nao fornece labels semanticos gold por token. Para viabilizar a tarefa de desambiguacao, foi criada uma camada derivada de sentidos contextuais binarios por glossa.

Etapa:

- `src/salembohm/data/sense_induction.py`
- `src/salembohm/cli/induce_phoenix_senses.py`

### 4.1 Representacao de contexto para inducao

Para cada token candidato, a inducao usa um documento textual formado por:

- traducao em alemao da sentenca, normalizada;
- glossas vizinhas a esquerda;
- glossas vizinhas a direita.

Prefixos usados nas features:

- `tr_` para palavras da traducao;
- `lg_` para glossas a esquerda;
- `rg_` para glossas a direita.

### 4.2 Metodo de inducao

Para cada glossa:

1. vetorizacao com `TF-IDF`;
2. clustering binario com `KMeans(n_clusters=2)`;
3. auditoria por:
   - numero minimo de ocorrencias;
   - tamanho minimo de cluster;
   - cobertura minima em `train`, `val` e `test`;
   - `silhouette score` minimo;
4. atribuicao de labels:
   - `GLOSS__sense_a`
   - `GLOSS__sense_b`

### 4.3 Glossas aceitas no experimento

Glossas que passaram no filtro:

- `ABEND`
- `DEUTSCH`
- `GUT`
- `LAND`
- `LANG`
- `MORGEN`
- `RUHIG`
- `SEHEN`
- `WETTER`
- `WIE`

Artefatos gerados:

- manifesto derivado: `data/phoenix2014t_induced_tokens.jsonl`
- auditoria: `data/phoenix2014t_induced_tokens.summary.json`
- mapa `sample_id -> sense_label`: `data/phoenix2014t_induced_tokens.sense_map.txt`

Resumo do subset ambiguo final:

- `3947` tokens
- `10` glossas ambiguas
- `20` sentidos
- splits:
  - `train = 3383`
  - `val = 273`
  - `test = 291`

## 5. Preprocessamento visual

Etapa:

- `src/salembohm/cli/preprocess.py`
- `src/salembohm/data/video.py`

Configuracao usada no experimento principal:

- `clip_mode = target_window`
- `context_left_seconds = 2.0`
- `context_right_seconds = 2.0`
- `frame_size = 64`
- `fps alvo = 12.5`

Fluxo:

1. carregar os frames PNG da sentenca;
2. extrair uma janela ao redor do alvo;
3. redimensionar para `64 x 64`;
4. salvar o clip em `.npy`;
5. rebalancear o `start_frame` e `end_frame` para o eixo temporal local do clip.

Artefatos:

- manifesto preprocessado: `data/phoenix2014t_induced_tokens.preprocessed.jsonl`
- cache RGB: `data/preprocessed/phoenix2014t_induced/rgb/*.npy`

Resumo:

- `3947` clips preprocessados
- cache final: `3.6G`

## 6. Loader e estrutura de batch

Etapa:

- `src/salembohm/data/dataset.py`

### 6.1 Estrutura por amostra

Cada amostra retornada pelo dataset contem:

- `rgb`
- `pose`
- `face`
- `hands`
- `target_mask`
- `valid_mask`
- `target_span`
- `gloss_id`
- `sense_id`

### 6.2 Operacoes no dataset

- carregamento do `.npy` RGB;
- reamostragem temporal para `target_fps`;
- recorte de contexto conforme o modo de experimento;
- criacao de `target_mask` binaria;
- normalizacao RGB com media e desvio padrao tipo ImageNet;
- collate com padding temporal via `SequenceCollator`.

### 6.3 Streams efetivamente usados no run principal

Embora a pipeline suporte multimodalidade completa, o run executado no PHOENIX 2014T induzido foi:

- `use_rgb = true`
- `use_pose = false`
- `use_face = false`
- `use_hands = false`
- `use_kinematics = false`

Ou seja, o experimento principal foi `RGB-only`.

## 7. Modelo de desambiguacao contextual

Etapa:

- `src/salembohm/models/contextual.py`
- `src/salembohm/models/modules.py`

### 7.1 Entradas

Entradas por batch:

- `rgb`: tensor `[B, T, 3, H, W]`
- `target_mask`: `[B, T]`
- `valid_mask`: `[B, T]`

Streams opcionais suportados:

- `pose`
- `face`
- `hands`

### 7.2 Encoder RGB

Componente:

- `RGBFrameEncoder`

Arquitetura:

- `Conv2d(3 -> 32)` + `BatchNorm2d` + `ReLU` + `MaxPool2d`
- `Conv2d(32 -> 64)` + `BatchNorm2d` + `ReLU` + `MaxPool2d`
- `Conv2d(64 -> hidden_dim)` + `BatchNorm2d` + `ReLU`
- `AdaptiveAvgPool2d(1)`
- `Linear(hidden_dim -> d_model)`

No run principal:

- `rgb_hidden_dim = 96`
- `d_model = 96`

### 7.3 Encoder de landmarks

Componente:

- `LandmarkStreamEncoder`

Arquitetura:

- `LayerNorm`
- `Linear(input_dim -> hidden_dim)`
- `GELU`
- `Dropout`
- `Linear(hidden_dim -> d_model)`

No run principal, esses encoders ficaram desativados.

### 7.4 Embedding da mascara do alvo

Componente:

- `nn.Embedding(2, d_model)`

Funcao:

- informar explicitamente ao modelo onde esta o token-alvo no eixo temporal.

### 7.5 Encoder contextual

Opcoes suportadas:

- `BiLSTMContextEncoder`
- `TransformerContextEncoder`
- `TemporalConvEncoder`

No run principal foi usado:

- `context_encoder = bilstm`

Arquitetura do BiLSTM:

- `nn.LSTM`
- bidirecional
- `hidden_size = d_model / 2`
- projecao final `Linear(d_model -> d_model)`

Configuracao usada:

- `lstm_layers = 1`
- `dropout = 0.1`

### 7.6 Decomposicao esquerda / alvo / direita

Depois do encoder temporal, o modelo constroi:

- contexto esquerdo: `h_left`
- representacao do alvo: `h_target`
- contexto direito: `h_right`

Operacao:

- `masked_mean` sobre as regioes definidas por `left_mask`, `target_mask`, `right_mask`

### 7.7 Cross-attention alvo-contexto

Componente:

- `nn.MultiheadAttention(batch_first=True)`

Uso:

- `query = h_target`
- `key = contextualized`
- `value = contextualized`

Saida:

- `h_ctx`
- pesos de atencao temporal para explicabilidade

Configuracao usada:

- `num_heads = 4`
- `cross_attention = true`

### 7.8 Fusão final

O vetor final e:

- `concat([h_left, h_target, h_right, h_ctx])`

Depois passa por:

- `LayerNorm`
- `Linear`
- `GELU`
- `Dropout`

### 7.9 Cabecas de saida

Saidas:

- `gloss_logits`
- `sense_logits`

Cada uma implementada com:

- `Linear(representation_dim -> num_classes)`

No experimento final:

- `num_glosses = 10`
- `num_senses = 20`

## 8. Modos de baseline suportados

O modelo suporta os seguintes modos em `baseline_mode`:

- `target_context`
- `local_only`
- `context_only`
- `left_context_only`
- `right_context_only`

O run principal foi:

- `target_context`

Baseline comparativo executado:

- `local_only`

## 9. Funcao de perda

Etapa:

- `src/salembohm/losses.py`

Perda total:

`loss = lambda_gloss * gloss_loss + lambda_sense * sense_loss + lambda_triplet * triplet_loss`

Componentes:

- `gloss_loss`: `cross_entropy`
- `sense_loss`: `cross_entropy`
- `triplet_loss`: hard triplet sobre embeddings normalizados

Objetivo do triplet:

- aproximar amostras com mesma glossa e mesmo sentido;
- afastar amostras com mesma glossa e sentidos diferentes.

Configuracao usada:

- `lambda_gloss = 0.5`
- `lambda_sense = 1.0`
- `lambda_triplet = 0.1`
- `triplet_margin = 0.3` via default da configuracao

Tambem ha suporte a:

- `class weights`
- `focal loss`

## 10. Treinamento

Etapa:

- `src/salembohm/training.py`
- `src/salembohm/cli/train.py`

### 10.1 Otimizacao

Otimizador:

- `AdamW`

Scheduler suportado:

- `cosine`
- `ReduceLROnPlateau`

No run principal:

- `scheduler = cosine`
- `warmup_steps = 20`

### 10.2 Dataloader

Otimizacoes usadas:

- `pin_memory = true` em CUDA
- `non_blocking = true` na transferencia para GPU
- `persistent_workers = true` quando `num_workers > 0`

Configuracao usada:

- `train_batch_size = 24`
- `eval_batch_size = 32`
- `num_workers = 8`

### 10.3 Device e ambiente

Hardware usado:

- `NVIDIA GeForce RTX 5090`

Stack usada:

- `torch 2.10.0+cu130`
- CUDA visivel no Python

Configuracao do run:

- `device = cuda`
- artefatos em:
  - `artifacts/phoenix2014t_induced_contextual`
  - `artifacts/phoenix2014t_induced_local`

## 11. Avaliacao

Etapa:

- `src/salembohm/metrics.py`
- `src/salembohm/cli/evaluate.py`

Metricas calculadas:

- `gloss_accuracy`
- `gloss_macro_f1`
- `sense_accuracy`
- `sense_macro_f1`
- `sense_ece`
- matriz de confusao global
- accuracy por glossa
- AUROC binario por glossa quando aplicavel
- intervalos de confianca por bootstrap

Configuracao usada:

- `bootstrap_iterations = 128`

## 12. Ablações

Etapa:

- `src/salembohm/explainability.py`

Ablações suportadas:

- `no_face`
- `no_hands`
- `no_left_context`
- `no_right_context`

No run RGB-only:

- `no_face` e `no_hands` nao alteram o resultado porque esses streams estavam desligados;
- `no_left_context` e `no_right_context` servem para medir dependencia do contexto temporal.

## 13. Explicabilidade

Etapa:

- `src/salembohm/cli/explain.py`
- `src/salembohm/explainability.py`

Artefatos produzidos:

- pesos de atencao temporal
- saliency RGB por gradiente
- relatorio por amostra

Correcao aplicada:

- suporte a backward do saliency em CUDA com BiLSTM, evitando falha do cuDNN em modo `eval`.

Demo real pronta:

- `artifacts/phoenix2014t_demo/...`

Exemplo:

- `26May_2010_Wednesday_heute-7863::00002`

## 14. Configuracoes usadas no experimento final

Config contextual:

- `configs/phoenix2014t_induced_contextual.yaml`

Config baseline local:

- `configs/phoenix2014t_induced_local.yaml`

Parametros centrais:

- `target_fps = 12.5`
- `max_frames = 96`
- `frame_size = 64`
- `d_model = 96`
- `rgb_hidden_dim = 96`
- `lstm_layers = 1`
- `num_heads = 4`
- `epochs = 8`
- `learning_rate = 7e-4`
- `weight_decay = 1e-3`

## 15. Resultados obtidos

### 15.1 Modelo contextual

Arquivos:

- `artifacts/phoenix2014t_induced_contextual/metrics.json`
- `artifacts/phoenix2014t_induced_contextual/eval/test_metrics.json`

Resultados de teste:

- `sense_macro_f1 = 0.2156`
- `sense_accuracy = 0.3814`
- `sense_ece = 0.0842`
- `IC bootstrap macro-F1 = [0.1742, 0.2547]`

### 15.2 Baseline local

Arquivo:

- `artifacts/phoenix2014t_induced_local/metrics.json`

Resultados de teste:

- `sense_macro_f1 = 0.1201`
- `sense_accuracy = 0.2852`

### 15.3 Ganho contextual

Diferenca contextual menos local:

- `+0.0955` em `sense_macro_f1`
- `+0.0962` em `sense_accuracy`

### 15.4 Ablações

Arquivo:

- `artifacts/phoenix2014t_induced_contextual/eval/test_ablations.json`

Resultados:

- `no_left_context = 0.1883`
- `no_right_context = 0.1964`

Isso indica dependencia nao trivial do contexto temporal.

## 16. Limitacoes atuais

Limitacoes metodologicas:

- o PHOENIX nao fornece `sense labels` gold por token;
- os sentidos usados aqui sao induzidos automaticamente;
- o run principal foi `RGB-only`, embora a arquitetura suporte multimodalidade completa;
- para rigor semantico maximo, ainda e necessario um subset com anotacao humana de sentido.

## 17. Arquivos-chave da pipeline

Ingestao e manifest:

- `src/salembohm/data/phoenix.py`
- `src/salembohm/cli/import_phoenix2014t.py`
- `src/salembohm/data/manifest.py`
- `src/salembohm/data/schema.py`

Inducao de sentido:

- `src/salembohm/data/sense_induction.py`
- `src/salembohm/cli/induce_phoenix_senses.py`

Preprocessamento:

- `src/salembohm/cli/preprocess.py`
- `src/salembohm/data/video.py`

Dataset:

- `src/salembohm/data/dataset.py`

Modelo:

- `src/salembohm/models/contextual.py`
- `src/salembohm/models/modules.py`

Treino e avaliacao:

- `src/salembohm/losses.py`
- `src/salembohm/training.py`
- `src/salembohm/metrics.py`
- `src/salembohm/cli/train.py`
- `src/salembohm/cli/evaluate.py`

Explicabilidade:

- `src/salembohm/explainability.py`
- `src/salembohm/cli/explain.py`
