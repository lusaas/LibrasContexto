# Arquitetura Geral do Projeto SalemBohm

Este documento descreve, de forma integral, o projeto `SalemBohm` como ele existe no repositorio neste momento. O objetivo e registrar a arquitetura completa, o fluxo de dados, os contratos entre modulos, as decisoes de modelagem, os modos de execucao, os experimentos realizados e as limitacoes conhecidas.

O foco deste projeto e desambiguacao semantica contextual de sinais em video. Em vez de tratar o problema apenas como reconhecimento de glossa, o projeto formula a tarefa como classificacao do sentido contextual de um token sinalizado, mantendo tambem uma cabeca auxiliar de glossa.

O documento foi escrito a partir da implementacao real existente em:

- `src/salembohm`
- `configs`
- `tests`
- `README.md`
- `PlanoImplementacao.md`
- `testeAttention.md`
- artefatos em `artifacts`

Ele descreve tanto a arquitetura conceitual quanto a arquitetura operacional de software.

---

## 1. Objetivo do projeto

O problema que o projeto tenta resolver e:

`(video, posicao temporal do sinal-alvo, contexto da sentenca) -> (glossa, sentido contextual)`

Ou, de forma mais precisa:

- a entrada principal e um clipe de video que contem o sinal-alvo dentro de uma sentenca continua;
- o sistema sabe onde o alvo ocorre no eixo temporal;
- o sistema observa o alvo e o contexto ao redor;
- a saida principal e o `sense_label`, isto e, o sentido contextual atribuido ao token;
- a saida auxiliar e a `target_gloss`.

Essa formulacao implementa a hipotese central do projeto:

- a forma local do sinal nem sempre basta para resolver seu significado;
- o contexto temporal e discursivo ajuda a desambiguar;
- um modelo contextual deve superar um modelo puramente local.

---

## 2. Documentos de origem e evolucao da proposta

O projeto foi guiado por dois documentos de alto nivel:

### 2.1 `PlanoImplementacao.md`

Esse arquivo define a formulacao principal:

- tarefa token-level;
- validacao inicial no `RWTH-PHOENIX-Weather 2014T`;
- comparacao entre baselines locais e contextuais;
- arquitetura multimodal com RGB, face, maos, pose e mascara do alvo;
- aprendizagem multitarefa de glossa e sentido;
- perdas contrastivas;
- metricas cientificas adequadas;
- pipeline reprodutivel.

### 2.2 `testeAttention.md`

Esse arquivo propõe uma extensao mais ambiciosa:

- uso de Transformer temporal;
- atencao explicita;
- fusao multistream;
- uso mais forte de face, maos, pose e cinemática;
- separacao de streams com fusao posterior.

O estado atual do repositorio implementa ambos:

- a linha original contextual;
- a linha `v2` com melhorias de engenharia;
- a linha `v3` com multistream attention;
- a etapa automatizada de extracao de landmarks para ativar de fato os streams nao-RGB.

---

## 3. Estado atual do repositorio

Estrutura principal:

- `src/salembohm`
  codigo-fonte principal.
- `configs`
  configuracoes YAML de experimentos.
- `tests`
  testes sinteticos e de integracao.
- `data`
  manifests, datasets derivados, caches preprocessados e resumos.
- `artifacts`
  checkpoints, metricas, avaliacoes, ablations e relatórios de explicabilidade.
- `README.md`
  documentacao operacional resumida.
- `arquitetura.md`
  documento mais curto da pipeline.
- `ArquiteturaGeral.md`
  este documento.

Pacote Python:

- nome: `salembohm`
- versao: `0.1.0`
- Python: `>=3.12`

Dependencias declaradas em `pyproject.toml`:

- `mediapipe>=0.10.33`
- `numpy>=2.0`
- `Pillow>=12.0`
- `PyYAML>=6.0`
- `scikit-learn>=1.8`
- `torch>=2.10`
- `torchvision>=0.25`
- `umap-learn>=0.5`

Ferramentas externas esperadas pelo projeto:

- `ffprobe`
- `ffmpeg`

---

## 4. Visao geral da pipeline ponta a ponta

O fluxo operacional completo pode ser resumido assim:

1. obter videos/frames e anotacoes do corpus;
2. importar o corpus para um manifesto token-level;
3. opcionalmente induzir sentidos contextuais quando o corpus nao tem labels gold de sentido;
4. opcionalmente extrair landmarks automaticos de pose/face/maos;
5. preprocessar RGB e landmarks em caches `numpy`;
6. construir datasets PyTorch a partir do manifesto preprocessado;
7. treinar modelo contextual ou baseline;
8. avaliar no split escolhido;
9. rodar ablations;
10. gerar explicabilidade por atencao e saliency;
11. comparar versoes experimentais.

De forma mais concreta, a pipeline usada no PHOENIX 2014T foi:

1. `import_phoenix2014t`
2. `induce_phoenix_senses`
3. `preprocess`
4. `train`
5. `evaluate`
6. `explain`

Na extensao com landmarks automaticos:

1. `import_phoenix2014t`
2. `induce_phoenix_senses`
3. `extract_landmarks`
4. `preprocess`
5. `train`
6. `evaluate`
7. `explain`

---

## 5. Camada de configuracao

O sistema de configuracao esta em `src/salembohm/config.py`.

Ele usa dataclasses tipadas:

- `DataConfig`
- `ModelConfig`
- `TrainConfig`
- `ExperimentConfig`

### 5.1 `DataConfig`

Responsavel por:

- caminho do manifesto;
- diretorio de saida;
- fps alvo;
- tamanho maximo temporal;
- modo de contexto;
- tamanho espacial;
- batch sizes;
- numero de workers;
- ativacao de streams;
- parametros de augmentacao;
- parametros de normalizacao RGB;
- parametros de landmarks.

Campos mais importantes:

- `manifest_path`
- `output_dir`
- `target_fps`
- `max_frames`
- `context_mode`
- `left_context`
- `right_context`
- `frame_size`
- `train_batch_size`
- `eval_batch_size`
- `balanced_sampling`
- `use_rgb`
- `use_pose`
- `use_face`
- `use_hands`
- `use_kinematics`
- `root_landmark_index`
- `scale_pair`

### 5.2 `ModelConfig`

Responsavel por:

- escolha do baseline;
- tipo de encoder temporal;
- escolha entre arquitetura legacy e multistream attention;
- backbone visual;
- freezing do backbone;
- dimensoes latentes;
- numero de cabecas de atencao;
- numero de camadas;
- habilitacao de cross-attention;
- comportamento da cabeca de sentido;
- fonte de glossa usada para rotear a cabeca de sentido.

Campos mais importantes:

- `baseline_mode`
- `context_encoder`
- `attention_architecture`
- `rgb_backbone`
- `rgb_pretrained`
- `rgb_freeze_backbone`
- `rgb_unfreeze_last_block`
- `d_model`
- `num_heads`
- `transformer_layers`
- `lstm_layers`
- `tcn_layers`
- `cross_attention`
- `sense_head_mode`
- `sense_train_gloss_source`
- `sense_eval_gloss_source`

### 5.3 `TrainConfig`

Responsavel por:

- seed;
- dispositivo;
- numero de epocas;
- learning rate;
- weight decay;
- scheduler;
- early stopping;
- clipping de gradiente;
- pesos multitarefa;
- peso da loss triplet;
- focal loss;
- metrica monitorada;
- numero de iteracoes de bootstrap.

Campos mais importantes:

- `device`
- `epochs`
- `learning_rate`
- `weight_decay`
- `scheduler`
- `warmup_steps`
- `early_stopping_patience`
- `lambda_gloss`
- `lambda_sense`
- `lambda_triplet`
- `triplet_margin`
- `use_focal_loss`
- `monitor_metric`

### 5.4 `ExperimentConfig`

Une:

- `data`
- `model`
- `train`

e oferece:

- `from_yaml`
- `from_dict`
- `to_dict`

Esse objeto e o contrato central entre CLI, treino, avaliacao e checkpoint.

---

## 6. Modelo de dados central: `SampleRecord`

O contrato principal de dados esta em `src/salembohm/data/schema.py`.

Cada amostra do sistema e um `SampleRecord` com os campos:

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
- `video_path`
- `frame_dir_path`
- `rgb_path`
- `landmarks_path`
- `source_dataset`
- `metadata`

Significado:

- `sample_id`
  identificador unico do token.
- `split`
  `train`, `val`, `test` ou outro valor equivalente.
- `sentence_id`
  identificador da sentenca origem.
- `target_gloss`
  glossa do token-alvo.
- `sense_label`
  sentido semantico ou pseudo-sentido induzido.
- `start_frame`, `end_frame`
  intervalo do token no eixo temporal.
- `num_frames`
  comprimento total do clipe ou da sentenca armazenada.
- `fps`
  taxa de amostragem temporal associada ao material.
- `rgb_path`
  cache preprocessado de frames.
- `landmarks_path`
  cache preprocessado ou bruto de landmarks.
- `metadata`
  espaco extensivel para traducao, orth, token index, coverage, bbox e outras anotacoes.

A propriedade `target_length` computa:

- `max(1, end_frame - start_frame + 1)`

---

## 7. Manifests e operacoes sobre manifests

Arquivo: `src/salembohm/data/manifest.py`

Esse modulo implementa operacoes gerais sobre manifests, independentemente do corpus especifico.

### 7.1 Funcoes principais

- `load_manifest`
- `save_manifest`
- `flatten_sentence_annotations`
- `load_json_rows`
- `filter_candidates`
- `assign_grouped_splits`
- `summarize_splits`

### 7.2 Formatos suportados

Entrada:

- `.json`
- `.jsonl`
- `.csv`

Saida:

- `.json`
- `.jsonl`

### 7.3 Validacao minima

Campos obrigatorios:

- `sample_id`
- `sentence_id`
- `target_gloss`
- `sense_label`
- `start_frame`
- `end_frame`
- `num_frames`
- `fps`

### 7.4 Filtragem de candidatos

`filter_candidates` permite restringir exemplos com base em:

- frequencia minima de glossa;
- numero minimo de frames do segmento;
- oclusao maxima;
- exigencia de ao menos dois sentidos por glossa.

### 7.5 Split agrupado

`assign_grouped_splits` evita vazamento temporal ou estrutural mantendo grupos no mesmo split.

Por padrao:

- agrupa por `sentence_id`

mas pode usar outros campos.

### 7.6 Resumo de splits

`summarize_splits` produz:

- total de `train`, `val`, `test`
- contagem por glossa em cada split

---

## 8. Ingestao de dados: PHOENIX

Arquivo principal: `src/salembohm/data/phoenix.py`

O projeto suporta duas rotas de importacao para o ecossistema PHOENIX:

1. importacao de `*.isolated.csv`
2. importacao do bundle completo `2014T` com alinhamentos frame-level

### 8.1 Importacao `*.isolated.csv`

Usada por:

- `src/salembohm/cli/import_phoenix.py`

Funcoes:

- `collect_phoenix_isolated_csvs`
- `parse_phoenix_isolated_csv`

Fluxo:

1. localizar arquivos `*.isolated.csv`;
2. inferir split a partir do path;
3. localizar o video correspondente;
4. consultar metadados do video com `ffprobe`;
5. converter tempos em segundos para frames;
6. construir `SampleRecord`.

Essa rota e util quando se quer trabalhar com anotacoes isoladas a partir do formato oficial.

### 8.2 Importacao do corpus `RWTH-PHOENIX-Weather 2014T`

Usada por:

- `src/salembohm/cli/import_phoenix2014t.py`

Funcoes principais:

- `load_gloss_map`
- `load_corpus_rows`
- `parse_phoenix2014t_alignment_bundle`
- `_parse_alignment_file`
- `collapse_alignment`

Fluxo:

1. ler `stream-0.gloss-output.map`;
2. ler os `*.corpus.csv` de `train`, `dev`, `test`;
3. ler os arquivos `*.framealignment`;
4. agrupar labels frame a frame por sentenca;
5. colapsar sequencias contiguas de mesma glossa;
6. criar um token para cada segmento contiguo;
7. ligar esse token a:
   - sentenca,
   - traducao,
   - orth,
   - signer,
   - diretorio de frames.

### 8.3 Glossas especiais

O parser conhece glossas especiais, por exemplo:

- `garbage`
- `__ON__`
- `__OFF__`
- `__PU__`
- `__EMP__`
- `__HOLD__`
- `__LEFTHAND__`

Por padrao, essas labels sao descartadas, salvo quando `--keep-special-glosses` e usado.

### 8.4 Manifest bruto gerado no projeto

Artefato:

- `data/phoenix2014t_tokens.jsonl`

Resumo observado:

- `62497` tokens
- `8228` sentencas
- `1192` glossas

Resumo salvo:

- `data/phoenix2014t_tokens.summary.json`

---

## 9. Inducao de sentidos contextuais

Arquivo principal:

- `src/salembohm/data/sense_induction.py`

CLI:

- `src/salembohm/cli/induce_phoenix_senses.py`

### 9.1 Motivacao

O corpus PHOENIX oficial nao oferece labels gold de sentido semantico por token. Para viabilizar o experimento de desambiguacao, o projeto cria uma camada derivada de pseudo-sentidos contextuais.

Esses pseudo-sentidos sao:

- binarios por glossa;
- induzidos automaticamente;
- auditados por criterios de separacao e cobertura.

### 9.2 Unidade de inducao

A inducao opera glossa por glossa. Para cada `target_gloss`, todos os tokens dessa glossa sao coletados e comparados uns contra os outros no espaco de contexto.

### 9.3 Documento de contexto

Para cada token, `_build_context_document` constrói um texto artificial combinando:

- traducao da sentenca;
- glossas a esquerda;
- glossas a direita.

Prefixos usados:

- `tr_` para tokens da traducao;
- `lg_` para glossas a esquerda;
- `rg_` para glossas a direita.

Exemplo conceitual:

- traducao: `liebe zuschauer guten abend`
- glossas proximas: esquerda e direita do token
- documento final:
  `tr_liebe tr_zuschauer tr_guten tr_abend lg_x rg_y ...`

### 9.4 Normalizacao textual

O texto da traducao passa por:

- tokenizacao por regex;
- lowercasing;
- remocao de palavras curtas;
- remocao de stopwords alemas comuns.

### 9.5 Vetorizacao e clustering

Para cada glossa:

1. `TfidfVectorizer`
2. `ngram_range=(1,2)`
3. `sublinear_tf=True`
4. `max_features` configuravel
5. `KMeans(n_clusters=2, n_init=20)`

### 9.6 Auditoria do candidato

Um candidato so e aceito se passar por todos os filtros:

- `min_occurrences`
- `min_cluster_size`
- `silhouette_threshold`
- cobertura minima em `train`
- cobertura minima em `val`
- cobertura minima em `test`

Razoes de rejeicao implementadas:

- `insufficient_occurrences`
- `empty_vocabulary`
- `insufficient_context_features`
- `single_context_cluster`
- `cluster_too_small`
- `low_cluster_separation`
- `insufficient_train_coverage`
- `insufficient_val_coverage`
- `insufficient_test_coverage`
- `pruned_by_max_glosses`

### 9.7 Estabilizacao de labels

Como `KMeans` nao garante ordem semantica dos clusters, o codigo estabiliza os labels com base em assinatura lexical dos centroides. Depois disso, os clusters viram:

- `GLOSS__sense_a`
- `GLOSS__sense_b`

### 9.8 Metadados agregados por candidato

Cada `GlossSenseCandidate` guarda:

- glossa;
- status de aceitacao;
- motivo;
- numero de amostras;
- `silhouette`;
- dimensao vetorial;
- tamanhos de cluster;
- cobertura por split e cluster;
- top terms por cluster;
- traducoes exemplo por cluster;
- mapa `sample_id -> sense_label`.

### 9.9 Aplicacao dos sentidos induzidos

`apply_induced_senses`:

- filtra apenas registros pertencentes a glossas aceitas;
- troca `sense_label`;
- registra em `metadata`:
  - `sense_source = phoenix_context_induction`
  - `sense_cluster_terms`
  - `sense_cluster_silhouette`

### 9.10 Artefatos gerados no projeto

- manifesto derivado:
  `data/phoenix2014t_induced_tokens.jsonl`
- resumo:
  `data/phoenix2014t_induced_tokens.summary.json`
- mapa:
  `data/phoenix2014t_induced_tokens.sense_map.txt`

Subset final aceito:

- `3947` tokens
- `10` glossas ambiguas
- `20` sentidos

Glossas aceitas:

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

Splits observados:

- `train = 3383`
- `val = 273`
- `test = 291`

### 9.11 Limite metodologico dessa camada

Esses sentidos:

- nao sao gold;
- nao sao anotacoes humanas semanticas oficiais do corpus;
- sao pseudo-labels contextuais induzidos.

Isso e suficiente para validar mecanismos de engenharia e comparacoes de modelos, mas nao basta para uma afirmacao linguistica final com rigor maximo sobre semantica humana.

---

## 10. Extracao automatizada de landmarks

Arquivo principal:

- `src/salembohm/data/landmark_extraction.py`

CLI:

- `src/salembohm/cli/extract_landmarks.py`

### 10.1 Papel dessa etapa

O projeto originalmente aceitava `landmarks_path` como entrada pronta. Depois, foi adicionada uma etapa automatizada para materializar esses landmarks a partir do proprio video ou diretorio de frames.

Essa extensao permite executar a arquitetura multistream real sem depender de anotacoes manuais externas.

### 10.2 Fonte dos landmarks

O sistema usa:

- MediaPipe Holistic Landmarker

Modelo baixado automaticamente:

- `holistic_landmarker.task`

Caminho default local:

- `.cache/salembohm/models/holistic_landmarker.task`

### 10.3 Fontes visuais aceitas

Um `SampleRecord` pode ser rastreado a partir de:

- `frame_dir_path`
- `video_path`
- `rgb_path`

O extrator resolve a fonte com `_resolve_record_source`.

### 10.4 Agrupamento por fonte

Como muitos tokens pertencem a uma mesma sentenca, `build_source_jobs` agrupa registros por fonte de video. Isso evita reprocessar a mesma sentenca repetidas vezes.

### 10.5 Saidas por frame

O extrator produz:

- `pose`: `[T, 33, 4]`
- `face`: `[T, 478, 3]`
- `hands`: `[T, 42, 3]`

Para `pose`, as 4 coordenadas sao:

- `x`
- `y`
- `z`
- `visibility`

Para `face` e `hands`, sao:

- `x`
- `y`
- `z`

As duas maos sao concatenadas no eixo de joints:

- 21 landmarks da esquerda
- 21 landmarks da direita

### 10.6 Modo de execucao

O extrator suporta:

- processamento sequencial;
- `ProcessPoolExecutor` com `spawn`;
- reuso de um detector por processo;
- `skip_existing`.

### 10.7 Tratamento de timestamps

O MediaPipe em modo `VIDEO` exige timestamps monotonicamente crescentes. O codigo usa `_TIMESTAMP_OFFSET_MS` global por processo para garantir isso entre jobs consecutivos.

### 10.8 Cobertura

Para cada fonte, o sistema registra quantos frames tiveram deteccao valida para:

- pose
- face
- mao esquerda
- mao direita

### 10.9 Artefatos gerados

Saida principal:

- manifesto atualizado com `landmarks_path`
- arquivos `.npz` por fonte em `output_dir/landmarks`
- `summary.json`

### 10.10 Cobertura observada no projeto

No run completo do PHOENIX induzido:

- `2699` fontes
- `316533` frames

Cobertura agregada:

- `pose = 1.0000`
- `face = 0.9133`
- `left_hand = 0.6800`
- `right_hand = 0.7810`

Manifesto resultante:

- `data/phoenix2014t_induced_tokens.landmarks.jsonl`

Resumo:

- `data/landmarks/phoenix2014t_induced_raw/summary.json`

### 10.11 Limite metodologico dessa etapa

Esses landmarks sao:

- automaticos;
- estimados por detector;
- ruidosos;
- nao equivalem a anotacoes humanas gold.

Ou seja, habilitam engenharia multimodal, mas nao substituem ground truth humano.

---

## 11. Processamento de landmarks

Arquivo:

- `src/salembohm/data/landmarks.py`

Esse modulo transforma landmarks crus em representacoes prontas para o dataset.

### 11.1 `load_raw_landmark_arrays`

Carrega:

- `.npz` contendo `pose`, `face`, `hands`
- ou `.npy` simples, assumido como `pose`

### 11.2 `interpolate_missing`

Substitui `NaN` ao longo do tempo por interpolacao linear.

Se um canal inteiro nao tiver valores validos:

- ele vira zero.

### 11.3 `normalize_landmarks`

Executa:

1. centralizacao por joint raiz;
2. normalizacao por escala.

A escala pode ser:

- norma global do frame;
- ou distancia entre um par de joints (`scale_pair`).

### 11.4 `append_kinematics`

Concatena:

- posicao
- velocidade
- aceleracao

ao longo da ultima dimensao.

### 11.5 `load_landmarks`

Pipeline completa:

1. carregar arrays crus;
2. interpolar faltantes;
3. normalizar;
4. opcionalmente adicionar cinemática;
5. flatten temporal por stream.

Saida por stream:

- `[T, J * D]`

---

## 12. Video e decodificacao

Arquivo:

- `src/salembohm/data/video.py`

### 12.1 `probe_video`

Usa `ffprobe` para obter:

- largura
- altura
- `r_frame_rate`
- duracao
- numero de frames

### 12.2 `decode_video_to_numpy`

Usa `ffmpeg` para:

- cortar por tempo;
- aplicar `fps`;
- aplicar crop;
- redimensionar;
- retornar frames RGB crus em `numpy`.

### 12.3 `load_frame_dir_to_numpy`

Carrega:

- diretorios com frames `.png`

e permite:

- recorte por `start_frame` e `end_frame`;
- resize com PIL.

---

## 13. Preprocessamento offline

Arquivo principal:

- `src/salembohm/cli/preprocess.py`

### 13.1 Papel do preprocessamento

Essa etapa:

- materializa RGB em `.npy`;
- materializa landmarks em `.npz`;
- rebasa indices temporais do alvo para o novo clipe;
- produz um novo manifesto pronto para treino.

### 13.2 Modos de recorte

`clip_mode` pode ser:

- `full`
- `sentence`
- `target_window`

#### `full`

Mantem o video completo disponivel.

#### `sentence`

Usa a sentenca inteira.

#### `target_window`

Extrai uma janela temporal em torno do alvo, com:

- contexto esquerdo em segundos;
- contexto direito em segundos.

### 13.3 Fluxo para RGB

Se `video_path` existe:

1. resolver `start_time` e `duration`;
2. opcionalmente aplicar crop por `bbox`;
3. decodificar com `ffmpeg`;
4. redimensionar;
5. salvar `.npy`;
6. rebasar `start_frame` e `end_frame`.

Se `frame_dir_path` existe:

1. resolver `start_frame` e `end_frame`;
2. carregar frames `.png`;
3. redimensionar;
4. salvar `.npy`;
5. rebasar `start_frame` e `end_frame`.

### 13.4 Fluxo para landmarks

Se `landmarks_path` existe:

1. carregar arrays crus;
2. resolver limites temporais equivalentes ao clipe;
3. recortar landmarks para o mesmo trecho;
4. no caso de `video_path`, opcionalmente reamostrar para `target_fps`;
5. salvar `.npz`;
6. manter o caminho bruto original em `metadata["raw_landmarks_path"]`.

### 13.5 Campos rebalanceados

As funcoes:

- `_rebase_record_to_clip`
- `_rebase_record_to_frame_clip`

atualizam:

- `start_frame`
- `end_frame`
- `num_frames`
- metadados de clipping

### 13.6 Artefatos preprocessados importantes

RGB-only original:

- `data/phoenix2014t_induced_tokens.preprocessed.jsonl`

RGB-only v2 96x96:

- `data/phoenix2014t_induced_v2_96.preprocessed.jsonl`

RGB + landmarks automaticos:

- `data/phoenix2014t_induced_landmarks_v2_96.preprocessed.jsonl`

Smoke:

- `data/phoenix2014t_smoke_tokens.preprocessed.jsonl`

### 13.7 Resolucao e fps usados nas principais versoes

`v1`:

- `64x64`
- `12.5 fps`

`v2`:

- `96x96`
- `12.5 fps`

`v3` com landmarks:

- `96x96`
- `12.5 fps`

### 13.8 Observacao importante

No caso de `frame_dir_path`, o dataset ainda pode reamostrar temporalmente no carregamento. Portanto, preprocessamento e dataset trabalham em conjunto para garantir alinhamento entre RGB e landmarks.

---

## 14. Augmentacoes e transformacoes

Arquivo:

- `src/salembohm/data/transforms.py`

Transformacoes implementadas:

- `resize_frames`
- `random_spatial_jitter`
- `mild_blur`
- `temporal_mask`
- `landmark_dropout`

### 14.1 `random_spatial_jitter`

Simula pequena variacao de crop/zoom antes de redimensionar para `frame_size`.

### 14.2 `mild_blur`

Aplica blur medio simples via `avg_pool2d`.

### 14.3 `temporal_mask`

Mascara um intervalo temporal curto, zerando frames.

### 14.4 `landmark_dropout`

Mascara entradas de landmarks aleatoriamente para robustez.

### 14.5 Politica de uso

Durante treino:

- augmentacoes sao aplicadas.

Durante validacao/teste:

- apenas resize padrao e normalizacao.

---

## 15. Dataset PyTorch

Arquivo principal:

- `src/salembohm/data/dataset.py`

### 15.1 Estruturas principais

- `DisambiguationDataset`
- `SequenceCollator`
- `BalancedGlossSenseBatchSampler`
- `DatasetBundle`

### 15.2 `DatasetBundle`

Agrupa:

- dataset de treino
- dataset de validacao
- dataset de teste
- `gloss_to_id`
- `sense_to_id`
- `sense_ids_by_gloss`
- `input_dims`

### 15.3 Vocabularios

`build_vocab` cria mapeamentos ordenados lexicograficamente:

- label string -> id inteiro

Isso vale tanto para:

- glossas
- sentidos

### 15.4 `DisambiguationDataset.__getitem__`

Cada amostra retornada contem:

- `sample_id`
- `sentence_id`
- `signer_id`
- `target_gloss`
- `sense_label`
- `rgb`
- `pose`
- `face`
- `hands`
- `target_mask`
- `valid_mask`
- `target_span`
- `gloss_id`
- `sense_id`

### 15.5 Carregamento de RGB

Prioridade:

1. `rgb_path`
2. `frame_dir_path`
3. `video_path`

Depois:

- conversao para `torch.float32`
- permutacao para `[T, C, H, W]` se necessario
- normalizacao para `[0,1]`
- reamostragem temporal para `target_fps`

### 15.6 Carregamento de landmarks

Se `landmarks_path` existe:

1. `load_landmarks`
2. flatten por stream
3. reamostragem temporal para `target_fps`

Streams possiveis:

- `pose`
- `face`
- `hands`

### 15.7 Recorte contextual no dataset

`_crop_context` aplica recorte final dependendo de:

- `context_mode`
- `left_context`
- `right_context`
- `max_frames`

### 15.8 Mascaras temporais

`target_mask`

- booleana;
- marca frames do token-alvo.

`valid_mask`

- booleana;
- marca frames validos antes do padding.

Tambem sao derivados:

- contexto esquerdo
- contexto direito

durante o forward do modelo.

### 15.9 Colagem de batch

`SequenceCollator`:

- encontra o maior comprimento temporal do batch;
- padroniza tensores para esse tamanho;
- faz padding de RGB, pose, face, hands;
- preserva listas textuais e IDs.

Saidas do collator:

- `rgb`: `[B, T, C, H, W]`
- `pose`: `[B, T, D_pose]`
- `face`: `[B, T, D_face]`
- `hands`: `[B, T, D_hands]`
- mascaras e labels alinhados

### 15.10 Sampler balanceado por glossa e sentido

`BalancedGlossSenseBatchSampler` foi introduzido na `v2`.

Objetivo:

- montar batches mais informativos para desambiguacao;
- garantir coocorrencia de sentidos distintos da mesma glossa;
- ajudar a loss semantica e a triplet.

Mecanismo:

1. indexar exemplos por `gloss_id` e `sense_id`;
2. selecionar algumas glossas por batch;
3. para cada glossa, selecionar amostras equilibradas por sentido;
4. embaralhar indices finais do batch.

Restricoes:

- requer pelo menos uma glossa com dois ou mais sentidos.

### 15.11 `sense_ids_by_gloss`

Esse mapa e crucial para a cabeca binaria por glossa.

Ele liga:

- `gloss_id -> [sense_id_1, sense_id_2, ...]`

e e salvo tambem no checkpoint.

---

## 16. Encoders e blocos reutilizaveis

Arquivo:

- `src/salembohm/models/modules.py`

### 16.1 `masked_mean`

Faz pooling medio mascarado no tempo.

Usado para:

- alvo
- contexto esquerdo
- contexto direito

### 16.2 `derive_side_masks`

Deriva `left_mask` e `right_mask` a partir de:

- `target_mask`
- `valid_mask`

### 16.3 `RGBFrameEncoder`

Tem dois modos:

#### `small_cnn`

Arquitetura:

- `Conv2d -> BN -> ReLU -> MaxPool`
- `Conv2d -> BN -> ReLU -> MaxPool`
- `Conv2d -> BN -> ReLU`
- `AdaptiveAvgPool2d(1)`
- `Linear`

Era o encoder principal da `v1`.

#### `resnet18`

Arquitetura:

- usa `torchvision.models.resnet18`
- pode usar pesos pretreinados
- remove a FC final
- projeta o vetor final para `d_model`

Flags associadas:

- `rgb_pretrained`
- `rgb_freeze_backbone`
- `rgb_unfreeze_last_block`

Esse encoder passou a ser o principal da `v2` e `v3`.

### 16.4 `LandmarkStreamEncoder`

Cada stream de landmarks usa:

- `LayerNorm`
- `Linear(input_dim -> hidden_dim)`
- `GELU`
- `Dropout`
- `Linear(hidden_dim -> out_dim)`

Se o stream esta desabilitado ou tem dimensao zero:

- retorna tensor vazio adequado.

### 16.5 `SinusoidalPositionalEncoding`

Encoding posicional classico para Transformer.

### 16.6 `BiLSTMContextEncoder`

Usa:

- `nn.LSTM` bidirecional
- `pack_padded_sequence`
- `pad_packed_sequence`
- `Linear` final de projecao

### 16.7 `TemporalConvEncoder`

Implementa encoder temporal tipo TCN com:

- blocos `Conv1d`
- `GELU`
- `Dropout`
- `LayerNorm`

### 16.8 `TransformerContextEncoder`

Usa:

- `nn.TransformerEncoderLayer`
- `nn.TransformerEncoder`
- `norm_first=True`
- `dim_feedforward = d_model * 4`

---

## 17. Arquitetura principal do modelo

Arquivo:

- `src/salembohm/models/contextual.py`

Classe principal:

- `ContextualDisambiguationModel`

### 17.1 Streams suportados

`STREAM_NAMES`:

- `rgb`
- `face`
- `hands`
- `pose`

### 17.2 Submodulos internos

O modelo constroi:

- `rgb_encoder`
- `pose_encoder`
- `face_encoder`
- `hands_encoder`
- `mask_embedding`
- `stream_norms`
- encoders contextuais
- mecanismos de atencao
- `representation`
- `gloss_classifier`
- cabeca de sentido global ou por glossa

### 17.3 Mascara do alvo

`mask_embedding` e um embedding binario que codifica:

- frame fora do alvo
- frame dentro do alvo

Ele pode ser somado aos embeddings temporais quando `use_target_mask` esta ligado.

### 17.4 Modos de arquitetura

O projeto hoje implementa dois modos:

#### A. `legacy`

Fluxo:

1. codificar cada stream;
2. somar streams ativos em um tensor temporal unico;
3. opcionalmente somar embedding da mascara do alvo;
4. aplicar encoder temporal unico;
5. extrair:
   - `h_left`
   - `h_target`
   - `h_right`
   - `h_ctx`
6. concatenar e projetar.

#### B. `multistream_target_attention`

Fluxo:

1. codificar streams separadamente;
2. aplicar normalizacao e dropout por stream;
3. rodar encoder temporal separado por stream;
4. construir uma query do alvo;
5. fazer cross-attention da query sobre cada stream;
6. obter contexto por stream:
   - `contexts["rgb"]`
   - `contexts["face"]`
   - `contexts["hands"]`
   - `contexts["pose"]`
7. concatenar:
   - `target_query`
   - contexto RGB
   - contexto face
   - contexto hands
   - contexto pose
8. projetar para embedding final.

### 17.5 Baselines e mascaras de memoria

`baseline_mode` pode ser:

- `target_context`
- `local_only`
- `context_only`
- `left_context_only`
- `right_context_only`

Isso altera quais frames entram no calculo e quais partes do contexto ficam visiveis.

#### `target_context`

Usa alvo e contexto.

#### `local_only`

Usa apenas o alvo.

#### `context_only`

Ignora o alvo como query principal e depende do contexto total.

#### `left_context_only`

Usa alvo + contexto esquerdo.

#### `right_context_only`

Usa alvo + contexto direito.

### 17.6 Encoder temporal escolhivel

`_build_context_encoder` seleciona entre:

- `bilstm`
- `transformer`
- `tcn`

### 17.7 Forward no modo `legacy`

Etapas:

1. somar streams ativos;
2. opcionalmente somar `mask_embedding`;
3. construir mascara de frames permitidos;
4. aplicar `LayerNorm` e `Dropout`;
5. passar pelo encoder temporal;
6. fazer pooling mascarado de:
   - esquerda
   - alvo
   - direita
7. opcionalmente aplicar cross-attention do alvo para a sequencia inteira;
8. formar embedding final com concatenacao.

Dimensao da representacao antes da cabeca:

- `d_model * 4`

componentes:

- `h_left`
- `h_target`
- `h_right`
- `h_ctx`

### 17.8 Forward no modo `multistream_target_attention`

Etapas:

1. construir `memory_mask`;
2. para cada stream ativo:
   - opcionalmente somar mascara do alvo;
   - normalizar;
   - aplicar dropout;
   - mascarar memoria;
   - passar pelo encoder temporal especifico do stream;
3. somar representacoes normalizadas para formar `query_source`;
4. fazer pooling do alvo em `query_source`;
5. transformar isso em `target_query`;
6. para cada stream ativo:
   - fazer cross-attention da query com a sequencia do stream;
   - obter vetor de contexto por stream;
   - registrar pesos de atencao por stream;
7. concatenar query e contextos por stream;
8. gerar embedding final.

Dimensao da representacao antes da cabeca:

- `d_model * 5`

componentes:

- query do alvo
- contexto RGB
- contexto face
- contexto hands
- contexto pose

### 17.9 Cabeca de glossa

Sempre existe:

- `gloss_classifier = Linear(representation_dim, num_glosses)`

### 17.10 Cabeca de sentido: modo global

Na formulacao inicial:

- `sense_classifier = Linear(representation_dim, num_senses)`

Todos os sentidos competem no mesmo espaco.

### 17.11 Cabeca de sentido: modo `per_gloss_binary`

Introduzida na `v2`.

Em vez de um classificador global, o modelo cria um `ModuleDict`:

- uma pequena head para cada glossa

Cada head tem saida de tamanho:

- numero de sentidos validos daquela glossa

No caso do subset induzido, isso equivale a uma classificacao binaria por glossa.

### 17.12 Roteamento da cabeca de sentido

`_compute_sense_logits` e `_select_routed_gloss_ids` controlam qual head usar.

Durante treino:

- por configuracao, a glossa usada pode ser gold.

Durante avaliacao:

- pode ser gold;
- ou pode ser a glossa predita.

Isso permite medir:

- qualidade pura da desambiguacao sem erro de glossa;
- qualidade da pipeline completa.

### 17.13 Saidas do modelo

O forward retorna:

- `gloss_logits`
- `sense_logits`
- `embedding`
- `attention_weights`
- `stream_attention_weights`
- `context_sequence`

---

## 18. Evolucao arquitetural por versao

### 18.1 `v1`

Caracteristicas:

- RGB-only no experimento principal;
- `small_cnn`;
- `64x64`;
- `BiLSTM`;
- cabeca global de sentido;
- sem sampler balanceado;
- foco em provar que contexto supera `local_only`.

### 18.2 `v2`

Melhorias introduzidas:

- cabeca de sentido `per_gloss_binary`;
- `resnet18` pretreinada;
- resolucao `96x96`;
- sampler balanceado por glossa e sentido;
- sweep de triplet loss;
- experimento com focal loss;
- experimento com ajuste de `lambda_gloss`.

Essa versao foi a melhor em desempenho final.

### 18.3 `v3`

Melhorias introduzidas:

- suporte a `Transformer`;
- arquitetura `multistream_target_attention`;
- atencao separada por stream;
- suporte operacional real a `face`, `hands`, `pose`;
- integracao com landmarks automaticos.

Essa versao tornou a pipeline multimodal funcional, mas ainda nao superou a `v2` no protocolo atual.

### 18.4 `v4`

A `v4` nao e uma nova arquitetura de modelo, mas uma camada de validacao experimental e diagnostico em cima da melhor linha `v2`.

Ela introduz:

- sweeps sistematicos de tamanho de contexto;
- sweeps assimetricos esquerda/direita;
- comparacao formal entre `local_only`, `context_only` e `target_context`;
- ablation de mascara temporal do alvo;
- learning curves por fracao do treino;
- perturbacoes contrafactuais de inferencia;
- analise por glossa;
- analise de confusao;
- relatorios de calibracao;
- comparacao entre avaliacao com glossa predita e glossa gold;
- extracao e projecao de embeddings.

A `v4` e implementada principalmente em:

- `src/salembohm/v4.py`
- `src/salembohm/cli/run_v4.py`

### 18.5 `v5`

A `v5` tambem nao muda o modelo base. Ela empacota validacoes estatisticas e comparativas para transformar os achados da `v4` em evidencia agregada.

Ela introduz:

- geracao automatica de config `local_only` a partir da config contextual;
- seed sweeps pareados contextual vs local;
- comparacao agregada de deltas por seed;
- agregacao por glossa atraves de multiplas seeds;
- comparacao de embeddings contextual vs local;
- relatorio consolidado `report.json` e `report.md`.

A `v5` e implementada em:

- `src/salembohm/v5.py`
- `src/salembohm/cli/run_v5.py`

---

## 19. Losses

Arquivo:

- `src/salembohm/losses.py`

### 19.1 `compute_class_weights`

Calcula pesos inversamente proporcionais a frequencia para:

- glossa
- sentido

### 19.2 `focal_cross_entropy`

Implementacao de focal loss com:

- `gamma`
- pesos de classe opcionais

### 19.3 `hard_triplet_loss`

Objetivo:

- separar embeddings de mesma glossa e sentidos diferentes.

Para cada ancora:

- positivo: mesma glossa e mesmo sentido;
- negativo: mesma glossa e sentido diferente.

O codigo usa:

- embeddings normalizados;
- `torch.cdist`;
- positivo mais dificil;
- negativo mais dificil;
- margem `triplet_margin`.

Se o batch nao contem triplets validos:

- a loss vira zero.

### 19.4 `multitask_loss`

Combina:

- `gloss_loss`
- `sense_loss`
- `triplet_loss`

Formula:

`total = lambda_gloss * gloss_loss + lambda_sense * sense_loss + lambda_triplet * triplet`

Essa funcao tambem controla:

- uso de focal loss para glossa;
- uso de focal loss para sentido;
- uso de focal loss global.

---

## 20. Treinamento

Arquivo:

- `src/salembohm/training.py`

### 20.1 Estruturas centrais

- `TrainingArtifacts`
- `build_dataloaders`
- `create_model`
- `create_optimizer_and_scheduler`
- `train_one_epoch`
- `evaluate_model`
- `fit`
- `load_checkpoint`

### 20.2 Reprodutibilidade

`fit` chama `seed_everything`, que fixa:

- `random`
- `numpy`
- `torch`
- `torch.cuda`

### 20.3 Dataloaders

`build_dataloaders`:

- usa `SequenceCollator`;
- ativa `pin_memory` quando o dispositivo e CUDA;
- ativa `persistent_workers` quando `num_workers > 0`;
- pode usar:
  - `shuffle=True`
  - ou `BalancedGlossSenseBatchSampler`

### 20.4 Modelo e dispositivo

`create_model` instancia `ContextualDisambiguationModel`.

O treino pode rodar em:

- CPU
- CUDA

O projeto foi efetivamente executado em CUDA e validado em GPU forte.

### 20.5 Otimizador

Otimizador:

- `AdamW`

### 20.6 Schedulers

Suporte a:

- `LambdaLR` com warmup + cosine decay
- `ReduceLROnPlateau`

### 20.7 Treino por epoca

`train_one_epoch`:

1. move batch para o dispositivo;
2. executa forward;
3. calcula `multitask_loss`;
4. `zero_grad`;
5. `backward`;
6. clipping de gradiente se habilitado;
7. `optimizer.step`;
8. `scheduler.step` quando aplicavel;
9. acumula medias de loss.

### 20.8 Avaliacao

`evaluate_model`:

1. roda sem gradiente;
2. opcionalmente aplica transformacao de batch para ablations;
3. coleta:
   - logits
   - preds
   - probabilidades
   - labels verdadeiras
4. constroi `EvaluationResult`.

### 20.9 Early stopping

`fit` monitora a metrica definida em:

- `train.monitor_metric`

por padrao:

- `sense_macro_f1`

Se a metrica nao melhora por `early_stopping_patience`, o treino para.

### 20.10 Checkpoint

Ao salvar o melhor modelo, o checkpoint inclui:

- `model_state_dict`
- `config`
- `gloss_to_id`
- `sense_to_id`
- `sense_ids_by_gloss`
- `input_dims`

Isso torna o checkpoint auto-suficiente para avaliacao e explicabilidade.

### 20.11 Saidas de treino

`metrics.json` em cada diretorio de artefatos contem:

- `history`
- `best_val`
- `test`

---

## 21. Metricas

Arquivo:

- `src/salembohm/metrics.py`

### 21.1 Metricas implementadas

- `accuracy`
- `macro_f1_from_confusion`
- `expected_calibration_error`
- `binary_auroc`
- intervalos de confianca por bootstrap

### 21.2 Duas familias de metrica

O projeto mede separadamente:

- desempenho em glossa
- desempenho em sentido

As chaves principais sao:

- `gloss_accuracy`
- `gloss_macro_f1`
- `sense_accuracy`
- `sense_macro_f1`
- `sense_ece`

### 21.3 Calibracao

`expected_calibration_error` mede discrepancia entre:

- confianca prevista
- acuracia observada

### 21.4 AUROC por glossa

Para glossas com exatamente dois sentidos presentes no subconjunto avaliado, o sistema calcula:

- `per_gloss_auroc`

### 21.5 Bootstrap

`bootstrap_interval` calcula IC aproximados para:

- `sense_macro_f1`
- `sense_accuracy`

### 21.6 `EvaluationResult`

Objeto completo de avaliacao com:

- losses
- metricas globais
- confusion matrices
- metricas por glossa
- probabilidades
- predicoes
- intervalos bootstrap

---

## 22. Explicabilidade

Arquivo:

- `src/salembohm/explainability.py`

CLI:

- `src/salembohm/cli/explain.py`

### 22.1 Objetivo

Permitir inspecao de:

- onde o modelo olha no tempo;
- quais streams recebem mais atencao;
- quais pixels RGB influenciam a predicao.

### 22.2 `temporal_attention_summary`

Extrai:

- pesos de atencao temporal globais

### 22.3 `stream_attention_summary`

Extrai:

- pesos de atencao por stream

para:

- `rgb`
- `face`
- `hands`
- `pose`

### 22.4 `rgb_saliency`

Computa gradiente do logit do sentido verdadeiro em relacao a:

- `batch["rgb"]`

e toma valor absoluto do gradiente.

### 22.5 Ablations automatizadas

Transformacoes implementadas:

- `no_face`
- `no_hands`
- `no_left_context`
- `no_right_context`

`evaluate_ablation_suite` roda o mesmo avaliador com cada transformacao.

### 22.6 CLI `explain`

Fluxo:

1. localizar amostra por `sample_id`;
2. reconstruir batch unitario;
3. carregar checkpoint;
4. rodar forward;
5. calcular probabilidades;
6. calcular atencao temporal;
7. calcular atencao por stream;
8. calcular saliency RGB;
9. salvar:
   - `*_saliency.npz`
   - `*_report.json`

### 22.7 Artefatos de demo existentes

Ha demos geradas para exemplos reais do PHOENIX, incluindo relatórios JSON e visualizacoes.

---

## 23. CLIs do projeto

O pacote tem CLIs dedicadas para cada etapa.

### 23.1 `build_manifest`

Arquivo:

- `src/salembohm/cli/build_manifest.py`

Uso:

- construir manifesto token-level generico a partir de anotacoes;
- filtrar candidatos;
- gerar splits agrupados;
- salvar resumo.

### 23.2 `import_phoenix`

Arquivo:

- `src/salembohm/cli/import_phoenix.py`

Uso:

- importar anotacoes `*.isolated.csv` do ecossistema PHOENIX.

### 23.3 `import_phoenix2014t`

Arquivo:

- `src/salembohm/cli/import_phoenix2014t.py`

Uso:

- importar o corpus PHOENIX 2014T completo com alinhamentos frame-level.

### 23.4 `induce_phoenix_senses`

Arquivo:

- `src/salembohm/cli/induce_phoenix_senses.py`

Uso:

- construir subset ambiguo com dois sentidos por glossa;
- salvar auditoria e sense map.

### 23.5 `extract_landmarks`

Arquivo:

- `src/salembohm/cli/extract_landmarks.py`

Uso:

- extrair landmarks automaticos e atualizar manifesto.

### 23.6 `preprocess`

Arquivo:

- `src/salembohm/cli/preprocess.py`

Uso:

- materializar caches RGB e landmarks;
- rebasar indices temporais;
- produzir manifesto preprocessado.

### 23.7 `train`

Arquivo:

- `src/salembohm/cli/train.py`

Uso:

- executar treino a partir de YAML.

Saida no terminal:

- caminho do checkpoint
- output dir
- melhor `val sense_macro_f1`
- `test sense_macro_f1`

### 23.8 `evaluate`

Arquivo:

- `src/salembohm/cli/evaluate.py`

Uso:

- avaliar checkpoint;
- salvar metricas;
- opcionalmente rodar ablations.

### 23.9 `explain`

Arquivo:

- `src/salembohm/cli/explain.py`

Uso:

- gerar explicabilidade para uma amostra especifica.

### 23.10 `run_v4`

Arquivo:

- `src/salembohm/cli/run_v4.py`

Uso:

- executar suites experimentais e analiticas da `v4`.

Subcomandos:

- `context-curve`
  treina variantes com diferentes janelas de contexto.
- `left-right-sweep`
  treina variantes assimetricas de contexto esquerdo e direito.
- `context-baselines`
  treina `local_only`, `context_only` e `target_context`.
- `target-mask`
  treina ablation com e sem `use_target_mask`.
- `learning-curve`
  treina com fracoes do conjunto de treino.
- `transform-suite`
  avalia perturbacoes de inferencia sem retreino.
- `per-gloss`
  compara metricas contextual vs local por glossa.
- `confusion`
  gera analise de confusoes por sentido e glossa.
- `calibration`
  gera ECE e reliability diagram.
- `embeddings`
  salva embeddings e projecoes em 2D.
- `seed-sweep`
  repete runs em multiplas seeds.
- `compare-seeds`
  compara summaries contextual e local pareados.
- `delta-report`
  compara variantes contra uma variante de referencia.
- `gold-gap`
  mede a diferenca entre avaliacao com glossa predita e glossa gold.

### 23.11 `run_v5`

Arquivo:

- `src/salembohm/cli/run_v5.py`

Uso:

- executar ou recompor o pacote consolidado de analises `v5`.

Subcomandos:

- `full`
  roda seed sweeps contextual/local, compara seeds, agrega por glossa, compara embeddings e escreve relatorio final.
- `make-local-config`
  deriva uma config `local_only` a partir da config contextual.
- `aggregate-per-gloss`
  agrega resultados por glossa a partir de summaries de seeds.
- `embedding-compare`
  compara embeddings contextual e local.
- `write-report`
  escreve `report.json` e `report.md` a partir de artefatos ja existentes.

---

## 24. Tests e garantias cobertas

Arquivos:

- `tests/conftest.py`
- `tests/test_data_pipeline.py`
- `tests/test_landmark_roundtrip.py`
- `tests/test_model.py`
- `tests/test_sense_induction.py`
- `tests/test_training.py`
- `tests/test_v4.py`
- `tests/test_v5.py`

### 24.1 `conftest.py`

Define um experimento sintetico completo com:

- RGB artificial;
- landmarks artificiais;
- dois glossarios;
- dois sentidos por glossa;
- splits `train/val/test`.

### 24.2 `test_data_pipeline.py`

Valida:

- construcao do dataset bundle;
- shapes do collator;
- dimensoes de streams.

### 24.3 `test_landmark_roundtrip.py`

Valida:

- roundtrip de landmarks crus;
- preservacao de shape em `load_raw_landmark_arrays`;
- flatten correto em `load_landmarks`.

### 24.4 `test_model.py`

Valida forward para:

- `legacy`
- `multistream_target_attention`
- `global`
- `per_gloss_binary`
- diferentes `baseline_mode`

### 24.5 `test_sense_induction.py`

Valida:

- inducao binaria de sentidos em glossa ambigua sintetica;
- rejeicao de glossa nao ambigua;
- aplicacao correta dos pseudo-sentidos.

### 24.6 `test_training.py`

Valida comportamento funcional da hipotese central:

- modelo contextual supera `local_only`

no microcenário sintetico.

### 24.7 `test_v4.py`

Valida utilitarios e analises da camada `v4`, incluindo:

- overrides de configuracao;
- conversao de segundos para frames;
- construcao de transforms contrafactuais;
- alteracao de mascara do alvo;
- perturbacoes espaciais;
- comparacao de variants contra baseline;
- relatorios de gold gap e agregacoes auxiliares.

### 24.8 `test_v5.py`

Valida utilitarios da camada `v5`, incluindo:

- criacao de config `local_only`;
- selecao do melhor run por seed;
- escrita de relatorio consolidado;
- agregacao per-gloss com summaries sinteticos.

### 24.9 Estado atual da suite

A suite de testes esta organizada em:

- `7` arquivos `test_*.py`
- `11` testes coletados
- cobertura de dados, modelo, treino, landmarks, inducao de sentidos, `v4` e `v5`

Verificacao local:

- comando: `PYTHONPATH=src .venv/bin/pytest -q`
- resultado: `11 passed, 1 warning`
- warning observado: aviso do `TransformerEncoder` sobre `norm_first=True` e `enable_nested_tensor`.

---

## 25. Configuracoes de experimento

Os YAMLs em `configs` representam linhas experimentais distintas.

### 25.1 Configuracoes genericas

- `configs/phoenix_contextual.yaml`
- `configs/libras_micro.yaml`

### 25.2 PHOENIX smoke

- `configs/phoenix2014t_smoke.yaml`

### 25.3 Linha `v1`

- `configs/phoenix2014t_induced_contextual.yaml`
- `configs/phoenix2014t_induced_local.yaml`

### 25.4 Linha `v2`

- `configs/phoenix2014t_v2_step1.yaml`
- `configs/phoenix2014t_v2_step2.yaml`
- `configs/phoenix2014t_v2_step3.yaml`
- `configs/phoenix2014t_v2_step3_triplet005.yaml`
- `configs/phoenix2014t_v2_step3_triplet01.yaml`
- `configs/phoenix2014t_v2_step3_triplet02.yaml`
- `configs/phoenix2014t_v2_step3_gloss025.yaml`
- `configs/phoenix2014t_v2_step3_triplet01_focal.yaml`
- `configs/phoenix2014t_v2_step3_triplet01_gold_eval.yaml`

### 25.5 Linha `v3`

- `configs/phoenix2014t_v3_transformer_legacy.yaml`
- `configs/phoenix2014t_v3_attention_transformer.yaml`
- `configs/phoenix2014t_v3_attention_transformer_gold_eval.yaml`
- `configs/phoenix2014t_v3_attention_transformer_landmarks.yaml`
- `configs/phoenix2014t_v3_attention_transformer_landmarks_gold_eval.yaml`

### 25.6 Linha `v5`

- `configs/phoenix2014t_v5_best.yaml`

Essa config representa o setup contextual consolidado usado para o pacote de analises `v5`.

---

## 26. Artefatos e convencoes de saida

### 26.1 `data`

Contem:

- manifests brutos
- manifests derivados
- manifests preprocessados
- sense maps
- summaries
- caches preprocessados
- caches de landmarks

### 26.2 `artifacts/<run_name>`

Cada run de treino tende a conter:

- `best_model.pt`
- `metrics.json`
- `eval/test_metrics.json`
- `eval/test_ablations.json`
- `eval_gold/test_metrics.json`
- `explain/*`

### 26.3 Convencao de `metrics.json`

Contem:

- historico do treino
- melhor validacao
- resultado de teste medido ao final

### 26.4 Convencao de `eval/test_metrics.json`

Contem avaliacao formal por CLI.

### 26.5 Convencao de `eval_gold/test_metrics.json`

Contem avaliacao com a cabeca de sentido roteada por glossa gold.

Isso mede separadamente:

- erro de glossa
- erro semantico condicionado a glossa correta

### 26.6 Artefatos `v4`

O diretorio `artifacts/v4` contem analises e sweeps sobre a melhor linha `v2`.

Subdiretorios principais:

- `context_curve`
  variantes de tamanho de contexto.
- `left_right_sweep`
  variantes assimetricas esquerda/direita.
- `context_baselines`
  comparacao `local_only`, `context_only`, `target_context`.
- `target_mask`
  ablation treinada com e sem mascara temporal do alvo.
- `learning_curve_contextual`
  curva de aprendizado contextual.
- `learning_curve_local`
  curva de aprendizado local.
- `transform_suite`
  perturbacoes de inferencia sem retreino.
- `per_gloss` e `per_gloss_v2fair`
  estudos por glossa.
- `confusion_contextual`
  analise de confusao por sentido e glossa.
- `calibration_contextual`, `calibration_contextual_gold`, `calibration_local`, `calibration_local_v2fair`
  relatorios de calibracao.
- `embeddings_contextual` e `embeddings_local`
  embeddings e projecoes.

Arquivos agregados importantes:

- `artifacts/v4/v4_overview.md`
- `artifacts/v4/v4_overview.json`
- `artifacts/v4/gold_gap_best_v2.json`
- `artifacts/v4/seed_compare_contextual_vs_local.json`

### 26.7 Artefatos `v5`

O diretorio `artifacts/v5` contem o pacote consolidado de evidencia estatistica.

Arquivos principais:

- `artifacts/v5/v5_summary.json`
- `artifacts/v5/report.json`
- `artifacts/v5/report.md`
- `artifacts/v5/seed_compare.json`
- `artifacts/v5/local_only_config.yaml`

Subdiretorios principais:

- `seed_sweeps/contextual`
  runs contextuais por seed.
- `seed_sweeps/local`
  runs locais pareados por seed.
- `per_gloss`
  agregacao por glossa sobre seeds.
- `embeddings`
  comparacao de embeddings contextual vs local, incluindo projecoes e silhouette.

---

## 27. Historico experimental executado neste projeto

Esta secao descreve os runs que realmente foram materializados em `artifacts`.

### 27.1 `phoenix2014t_smoke`

Objetivo:

- validar pipeline end-to-end em subset pequeno.

Resultados principais:

- `val sense_macro_f1 = 0.2035`
- `test sense_macro_f1 = 0.1811`
- `test sense_accuracy = 0.2422`
- `test gloss_accuracy = 0.2656`

### 27.2 `phoenix2014t_induced_local`

Objetivo:

- baseline local da linha inicial.

Resultados principais:

- `val sense_macro_f1 = 0.2357`
- `test sense_macro_f1 = 0.1201`
- `test sense_accuracy = 0.2852`
- `test gloss_accuracy = 0.3643`

### 27.3 `phoenix2014t_induced_contextual`

Objetivo:

- baseline contextual da linha inicial.

Resultados principais:

- `val sense_macro_f1 = 0.2376`
- `test sense_macro_f1 = 0.2156`
- `test sense_accuracy = 0.3814`
- `test gloss_accuracy = 0.3711`

Conclusao:

- o modelo contextual superou o local.

### 27.4 `v2_step1`

Mudanca:

- cabeca de sentido `per_gloss_binary`
- sem triplet
- ainda com encoder visual antigo

Resultados:

- `val sense_macro_f1 = 0.2075`
- `test sense_macro_f1 = 0.1662`

Leitura:

- a mudanca isolada piorou.

### 27.5 `v2_step2`

Mudancas:

- `resnet18` pretreinada
- `96x96`
- cabeca binaria por glossa

Resultados:

- `val sense_macro_f1 = 0.5765`
- `test sense_macro_f1 = 0.5616`
- `test sense_accuracy = 0.7698`
- `test gloss_accuracy = 0.8179`

Leitura:

- o ganho principal veio do encoder visual e da resolucao.

### 27.6 `v2_step3`

Mudanca:

- sampler balanceado por glossa e sentido

Resultados:

- `val sense_macro_f1 = 0.5688`
- `test sense_macro_f1 = 0.5730`

Leitura:

- pequena melhora adicional.

### 27.7 Sweep de triplet na `v2`

`triplet = 0.05`

- `test sense_macro_f1 = 0.5904`

`triplet = 0.10`

- `test sense_macro_f1 = 0.6342`
- `test sense_accuracy = 0.7423`
- `test gloss_accuracy = 0.7973`
- `gold sense_macro_f1 = 0.8272`
- `gold sense_accuracy = 0.9210`

`triplet = 0.20`

- `test sense_macro_f1 = 0.5882`

Leitura:

- `0.10` foi o melhor ponto do grid testado.

### 27.8 Ajuste de pesos multitarefa

`lambda_gloss = 0.25`

- `test sense_macro_f1 = 0.5323`

Leitura:

- pior que o melhor setup.

### 27.9 Focal loss na cabeca de sentido

`triplet01_focal`

- `test sense_macro_f1 = 0.4422`

Leitura:

- piorou de forma clara nesse protocolo.

### 27.10 `v3_transformer_legacy`

Mudancas:

- encoder temporal `Transformer`
- arquitetura `legacy`

Resultados:

- `val sense_macro_f1 = 0.6191`
- `test sense_macro_f1 = 0.5374`
- `test sense_accuracy = 0.6735`

### 27.11 `v3_attention_transformer`

Mudancas:

- `Transformer`
- `multistream_target_attention`
- streams habilitados no modelo
- mas sem landmarks reais no manifesto

Resultados:

- `test sense_macro_f1 = 0.4887`
- `test sense_accuracy = 0.6357`
- `test gloss_accuracy = 0.6907`
- `gold sense_macro_f1 = 0.7775`
- `gold sense_accuracy = 0.9141`

Leitura:

- funcional, mas inferior a `v2`.

### 27.12 `v3_attention_transformer_landmarks`

Mudancas:

- landmarks automaticos reais via MediaPipe
- manifesto com `landmarks_path`
- multistream attention real

Resultados:

- `val sense_macro_f1 = 0.3098`
- `test sense_macro_f1 = 0.2734`
- `test sense_accuracy = 0.3162`
- `test gloss_accuracy = 0.3677`
- `gold sense_macro_f1 = 0.7639`
- `gold sense_accuracy = 0.8832`

Leitura:

- a pipeline multistream passou a usar streams reais;
- porem, no protocolo atual, o ruido dos landmarks automaticos e a sensibilidade da arquitetura pioraram a pipeline completa.

### 27.13 Melhor versao observada ate aqui

A melhor versao geral do projeto neste momento e:

- `phoenix2014t_v2_step3_triplet01`

porque ela atingiu:

- `test sense_macro_f1 = 0.6342`
- `test sense_accuracy = 0.7423`
- `gold sense_macro_f1 = 0.8272`
- `gold sense_accuracy = 0.9210`

### 27.14 Camada analitica `v4`

A `v4` foi criada para responder perguntas que o ranking simples de runs nao respondia sozinho.

Perguntas principais:

- quanto contexto e necessario?
- o contexto esquerdo e o direito contribuem igualmente?
- o ganho vem do alvo, do contexto, ou da combinacao dos dois?
- a mascara temporal do alvo e realmente importante?
- o efeito contextual aparece em regime de pouco dado?
- o modelo depende de regioes espaciais especificas?
- o modelo depende da posicao temporal correta do alvo?
- o resultado e melhor por todas as glossas ou apenas por algumas?
- quanto do erro final vem de erro de glossa usado para rotear a cabeca de sentido?
- os embeddings aprendidos separam sentidos de uma mesma glossa?

Implementacao:

- modulo: `src/salembohm/v4.py`
- CLI: `src/salembohm/cli/run_v4.py`
- base principal: `configs/phoenix2014t_v2_step3_triplet01.yaml`
- artefatos: `artifacts/v4`

#### 27.14.1 Curva de contexto

Artefatos:

- `artifacts/v4/context_curve/summary.json`
- `artifacts/v4/context_curve/curve.png`
- `artifacts/v4/context_curve/delta_vs_target_only.json`

Variantes:

- `target_only`
  usa apenas o alvo, sem contexto lateral.
- `context_0p5s`
  alvo mais `0.5s` de contexto de cada lado.
- `context_1p0s`
  alvo mais `1.0s` de contexto de cada lado.
- `context_2p0s`
  alvo mais `2.0s` de contexto de cada lado.
- `context_3p0s`
  alvo mais `3.0s` de contexto de cada lado.
- `sentence_truncated`
  sentenca inteira truncada por `max_frames`.

Resultados no split `test`:

- `target_only`: `sense_macro_f1 = 0.2345`, `sense_accuracy = 0.2027`, `gold sense_macro_f1 = 0.6913`
- `context_0p5s`: `sense_macro_f1 = 0.5646`, `sense_accuracy = 0.6598`, `gold sense_macro_f1 = 0.8397`
- `context_1p0s`: `sense_macro_f1 = 0.5931`, `sense_accuracy = 0.6529`, `gold sense_macro_f1 = 0.8238`
- `context_2p0s`: `sense_macro_f1 = 0.6342`, `sense_accuracy = 0.7423`, `gold sense_macro_f1 = 0.8272`
- `context_3p0s`: `sense_macro_f1 = 0.6342`, `sense_accuracy = 0.7423`, `gold sense_macro_f1 = 0.8272`
- `sentence_truncated`: `sense_macro_f1 = 0.6342`, `sense_accuracy = 0.7423`, `gold sense_macro_f1 = 0.8272`

Leitura:

- contexto curto ja melhora muito sobre `target_only`;
- `2.0s` por lado foi o melhor ponto observado;
- `3.0s` e sentenca truncada empataram com `2.0s`, sugerindo saturacao do contexto util nesse protocolo.

#### 27.14.2 Sweep esquerda/direita

Artefatos:

- `artifacts/v4/left_right_sweep/summary.json`
- `artifacts/v4/left_right_sweep/curve.png`
- `artifacts/v4/left_right_sweep/delta_vs_1p0_1p0.json`

Variantes:

- `left_0_right_2s`
  contexto futuro de `2.0s`, sem historico.
- `left_2_right_0s`
  historico de `2.0s`, sem futuro.
- `left_1_right_1s`
  contexto balanceado curto.
- `left_2_right_1s`
  mais historico que futuro.
- `left_1_right_2s`
  mais futuro que historico.

Resultados no split `test`:

- `left_0_right_2s`: `sense_macro_f1 = 0.4448`, `sense_accuracy = 0.4880`, `gold sense_macro_f1 = 0.7762`
- `left_2_right_0s`: `sense_macro_f1 = 0.5833`, `sense_accuracy = 0.6495`, `gold sense_macro_f1 = 0.8463`
- `left_1_right_1s`: `sense_macro_f1 = 0.5931`, `sense_accuracy = 0.6529`, `gold sense_macro_f1 = 0.8238`
- `left_2_right_1s`: `sense_macro_f1 = 0.5676`, `sense_accuracy = 0.6632`, `gold sense_macro_f1 = 0.8425`
- `left_1_right_2s`: `sense_macro_f1 = 0.5935`, `sense_accuracy = 0.6907`, `gold sense_macro_f1 = 0.8146`

Leitura:

- o futuro sozinho foi fraco;
- o historico sozinho foi forte;
- a melhor F1 do sweep assimetrico foi `left_1_right_2s`, mas ainda abaixo do melhor contexto simetrico `2.0s/2.0s`;
- a diferenca entre F1 e accuracy mostra que algumas glossas pequenas continuam instaveis.

#### 27.14.3 Baselines de contexto

Artefatos:

- `artifacts/v4/context_baselines/summary.json`
- `artifacts/v4/context_baselines/curve.png`
- `artifacts/v4/context_baselines/delta_vs_local_only.json`

Variantes:

- `local_only`
- `context_only`
- `target_context`

Resultados no split `test`:

- `local_only`: `sense_macro_f1 = 0.4375`, `sense_accuracy = 0.4364`, `gold sense_macro_f1 = 0.7670`
- `context_only`: `sense_macro_f1 = 0.1222`, `sense_accuracy = 0.1821`, `gold sense_macro_f1 = 0.7915`
- `target_context`: `sense_macro_f1 = 0.6342`, `sense_accuracy = 0.7423`, `gold sense_macro_f1 = 0.8272`

Leitura:

- contexto generico sem alvo nao resolve a tarefa fim-a-fim;
- alvo sozinho e melhor que contexto sozinho;
- alvo mais contexto e a condicao correta para a hipotese do projeto.

#### 27.14.4 Mascara temporal do alvo

Artefatos:

- `artifacts/v4/target_mask/summary.json`
- `artifacts/v4/target_mask/curve.png`
- `artifacts/v4/target_mask/delta_vs_with_target_mask.json`

Variantes:

- `with_target_mask`
- `without_target_mask`

Resultados no split `test`:

- `with_target_mask`: `sense_macro_f1 = 0.6342`, `sense_accuracy = 0.7423`, `gold sense_macro_f1 = 0.8272`
- `without_target_mask`: `sense_macro_f1 = 0.5668`, `sense_accuracy = 0.6495`, `gold sense_macro_f1 = 0.8375`

Leitura:

- remover a mascara piora a pipeline predita;
- em gold-conditioned a queda nao aparece da mesma forma, indicando que parte importante do impacto da mascara passa pelo acerto de glossa e pelo roteamento da cabeca de sentido.

#### 27.14.5 Learning curve

Artefatos:

- `artifacts/v4/learning_curve_contextual/summary.json`
- `artifacts/v4/learning_curve_contextual/curve.png`
- `artifacts/v4/learning_curve_local/summary.json`
- `artifacts/v4/learning_curve_local/curve.png`
- manifests fracionados em `artifacts/v4/learning_curve_local/manifests`

Frações testadas:

- `10%`
- `25%`
- `50%`
- `75%`
- `100%`

Resultados contextual vs local no split `test`:

- `010pct`: contextual `F1 = 0.2495`, local `F1 = 0.1645`, delta `+0.0850`
- `025pct`: contextual `F1 = 0.3653`, local `F1 = 0.2088`, delta `+0.1565`
- `050pct`: contextual `F1 = 0.4935`, local `F1 = 0.2771`, delta `+0.2165`
- `075pct`: contextual `F1 = 0.5757`, local `F1 = 0.4508`, delta `+0.1249`
- `100pct`: contextual `F1 = 0.6342`, local `F1 = 0.4375`, delta `+0.1968`

Leitura:

- o modelo contextual vence em todas as fracoes;
- a vantagem aparece mesmo em `10%` do treino;
- com `100%`, a vantagem contextual e de quase `+0.20` macro-F1.

#### 27.14.6 Suite de perturbacoes de inferencia

Artefato:

- `artifacts/v4/transform_suite/test_transform_suite.json`

Essa suite avalia o melhor checkpoint limpo com entradas modificadas, sem retreino.

Transformacoes implementadas:

- `target_mask_zero`
- `target_mask_center_only`
- `target_mask_dilated`
- `target_shift_minus_2`
- `target_shift_plus_2`
- `target_shift_minus_4`
- `target_shift_plus_4`
- `target_expand_2`
- `target_shrink_1`
- `occlusion_top`
- `occlusion_bottom`
- `occlusion_left`
- `occlusion_right`
- `occlusion_center`
- `context_zero`
- `context_shuffle`
- `context_swap_same_gloss`
- `context_swap_other_sense`

Piores quedas observadas contra o melhor F1 limpo `0.6342`:

- `target_mask_zero`: `F1 = 0.0801`, delta `-0.5541`
- `target_shift_plus_4`: `F1 = 0.2260`, delta `-0.4082`
- `context_zero`: `F1 = 0.2619`, delta `-0.3723`
- `target_shift_minus_4`: `F1 = 0.2633`, delta `-0.3709`
- `occlusion_bottom`: `F1 = 0.2677`, delta `-0.3665`
- `occlusion_left`: `F1 = 0.3364`, delta `-0.2978`
- `occlusion_center`: `F1 = 0.3540`, delta `-0.2802`
- `occlusion_top`: `F1 = 0.3719`, delta `-0.2623`

Transformacoes menos severas:

- `target_shrink_1`: `F1 = 0.5896`
- `target_mask_center_only`: `F1 = 0.4939`
- `target_shift_minus_2`: `F1 = 0.4839`
- `target_expand_2`: `F1 = 0.4771`
- `target_mask_dilated`: `F1 = 0.4771`

Leitura:

- a localizacao temporal do alvo e essencial;
- zerar contexto confirma que o contexto sustenta parte grande do desempenho;
- o modelo e sensivel a regioes espaciais das maos/tronco e ao deslocamento temporal para frente;
- trocar contexto por exemplos de outro sentido da mesma glossa derruba F1 para `0.4122`, reforcando que o contexto nao e apenas ruido decorativo.

#### 27.14.7 Analise por glossa

Artefatos:

- `artifacts/v4/per_gloss/per_gloss_study.json`
- `artifacts/v4/per_gloss_v2fair/per_gloss_study.json`
- arquivos `.csv` correspondentes.

No estudo `v2fair`, maiores ganhos contextual vs local:

- `MORGEN`: delta_F1 `+0.4274`, contextual `0.8620`, local `0.4347`, `n = 114`
- `LAND`: delta_F1 `+0.3814`, contextual `0.7564`, local `0.3750`, `n = 18`
- `WIE`: delta_F1 `+0.3333`, contextual `1.0000`, local `0.6667`, `n = 4`
- `ABEND`: delta_F1 `+0.2400`, contextual `0.8811`, local `0.6410`, `n = 36`
- `WETTER`: delta_F1 `+0.1845`, contextual `0.6775`, local `0.4930`, `n = 63`
- `GUT`: delta_F1 `+0.1667`, contextual `0.7451`, local `0.5784`, `n = 17`

Glossas neutras ou negativas:

- `LANG`: delta_F1 `+0.0303`
- `RUHIG`: delta_F1 `0.0000`
- `DEUTSCH`: delta_F1 `0.0000`
- `SEHEN`: delta_F1 `-0.3500`

Leitura:

- a vantagem contextual nao e uniforme;
- `MORGEN`, `LAND`, `ABEND` e `WETTER` sustentam grande parte da conclusao positiva;
- `SEHEN` e um caso problematico que precisa de auditoria semantica ou de dados.

#### 27.14.8 Gold gap

Artefato:

- `artifacts/v4/gold_gap_best_v2.json`

Comparacao no melhor checkpoint `v2`:

- avaliacao com glossa predita:
  - `sense_macro_f1 = 0.6342`
  - `sense_accuracy = 0.7423`
  - `gloss_accuracy = 0.7973`
  - `sense_ece = 0.2276`
- avaliacao com glossa gold:
  - `sense_macro_f1 = 0.8272`
  - `sense_accuracy = 0.9210`
  - `gloss_accuracy = 0.7973`
  - `sense_ece = 0.0523`
- delta gold menos predito:
  - `sense_macro_f1 = +0.1930`
  - `sense_accuracy = +0.1787`
  - `sense_ece = -0.1752`

Leitura:

- a desambiguacao condicionada a glossa correta e muito forte;
- grande parte do erro fim-a-fim vem do acoplamento com predicao de glossa e roteamento por glossa predita.

#### 27.14.9 Calibracao

Artefatos:

- `artifacts/v4/calibration_contextual/calibration_report.json`
- `artifacts/v4/calibration_contextual_gold/calibration_report.json`
- `artifacts/v4/calibration_local/calibration_report.json`
- `artifacts/v4/calibration_local_v2fair/calibration_report.json`
- reliability diagrams `.png`.

ECEs principais:

- contextual predito: `0.2276`
- contextual gold-conditioned: `0.0523`
- local na comparacao `v2fair`: `0.4921`

Leitura:

- a calibracao melhora muito quando a glossa correta e usada no roteamento;
- o baseline local `v2fair` ficou fortemente superconfiante;
- a ECE contextual predita ainda tem margem para calibracao explicita.

#### 27.14.10 Embeddings

Artefatos:

- `artifacts/v4/embeddings_contextual/embedding_summary.json`
- `artifacts/v4/embeddings_contextual/embedding_projection.png`
- `artifacts/v4/embeddings_local/embedding_summary.json`
- `artifacts/v4/embeddings_local/embedding_projection.png`

A rotina `collect_embeddings` salva:

- `sample_id`
- `gloss_label`
- `sense_label`
- `pred_gloss_label`
- `pred_sense_label`
- matriz de embeddings
- projecao 2D
- silhouette por glossa quando ha exemplos suficientes.

Metodos de projecao suportados:

- `umap`
- `tsne`
- `pca`
- `auto`

#### 27.14.11 Overview `v4`

Artefatos:

- `artifacts/v4/v4_overview.md`
- `artifacts/v4/v4_overview.json`

Esses arquivos consolidam:

- curva de contexto;
- sweep esquerda/direita;
- baselines;
- learning curve;
- gold gap;
- calibracao;
- piores perturbacoes;
- maiores ganhos por glossa.

A conclusao principal da `v4` e que a superioridade contextual nao depende de uma comparacao isolada: ela aparece em curva de contexto, baselines, learning curve, gold-conditioned evaluation e perturbacoes contrafactuais.

### 27.15 Camada consolidada `v5`

A `v5` empacota a validacao mais importante em um protocolo pareado por seeds.

Implementacao:

- modulo: `src/salembohm/v5.py`
- CLI: `src/salembohm/cli/run_v5.py`
- artefatos: `artifacts/v5`

Seeds executadas:

- `13`
- `17`
- `23`

#### 27.15.1 Seed sweep contextual vs local

Artefatos:

- `artifacts/v5/seed_sweeps/contextual/summary.json`
- `artifacts/v5/seed_sweeps/local/summary.json`
- `artifacts/v5/seed_compare.json`

Resultados agregados:

- contextual mean predicted F1: `0.5912`
- contextual mean predicted accuracy: `0.6987`
- contextual mean gold F1: `0.8233`
- local mean predicted F1: `0.4969`
- local mean predicted accuracy: `0.5029`
- local mean gold F1: `0.7708`

Deltas contextual menos local:

- predicted `sense_macro_f1`: `+0.0943`
- predicted `sense_accuracy`: `+0.1959`
- gold `sense_macro_f1`: `+0.0524`
- predicted `sense_ece`: `-0.1566`
- gold `sense_ece`: `-0.0189`

Wins contextual:

- `3/3` seeds em predicted `sense_macro_f1`
- `3/3` seeds em predicted `sense_accuracy`
- `3/3` seeds em gold `sense_macro_f1`
- `3/3` seeds em menor ECE predita

Leitura:

- a vantagem contextual permanece quando medida em seeds pareadas;
- a reducao de ECE tambem favorece o modelo contextual;
- a variancia existe, mas nao muda o sinal do resultado nas seeds testadas.

#### 27.15.2 Agregacao por glossa em multiplas seeds

Artefatos:

- `artifacts/v5/per_gloss/per_gloss_aggregate.json`
- `artifacts/v5/per_gloss/per_gloss_aggregate.csv`

Maiores ganhos medios:

- `LAND`: delta_F1 `+0.3752`, contextual `0.7779`, local `0.4027`, `n = 18`
- `MORGEN`: delta_F1 `+0.3002`, contextual `0.8253`, local `0.5251`, `n = 114`
- `WETTER`: delta_F1 `+0.1289`, contextual `0.6410`, local `0.5122`, `n = 63`
- `WIE`: delta_F1 `+0.1111`, contextual `0.9444`, local `0.8333`, `n = 4`
- `ABEND`: delta_F1 `+0.0828`, contextual `0.7956`, local `0.7129`, `n = 36`
- `GUT`: delta_F1 `+0.0820`, contextual `0.7352`, local `0.6532`, `n = 17`

Piores deltas medios:

- `SEHEN`: delta_F1 `-0.2692`, contextual `0.3212`, local `0.5904`, `n = 8`
- `DEUTSCH`: delta_F1 `-0.0535`, contextual `0.7339`, local `0.7873`, `n = 17`
- `RUHIG`: delta_F1 `-0.0509`, contextual `0.7269`, local `0.7778`, `n = 6`

Leitura:

- os ganhos principais da `v4` se mantem em media por seed;
- `SEHEN` continua sendo o principal caso negativo;
- glossas com `n` pequeno devem ser interpretadas com cautela.

#### 27.15.3 Comparacao de embeddings

Artefatos:

- `artifacts/v5/embeddings/embedding_comparison.json`
- `artifacts/v5/embeddings/embedding_comparison.png`
- `artifacts/v5/embeddings/contextual/embedding_summary.json`
- `artifacts/v5/embeddings/contextual/embedding_projection.png`
- `artifacts/v5/embeddings/local/embedding_summary.json`
- `artifacts/v5/embeddings/local/embedding_projection.png`

Resultados:

- mean silhouette contextual: `0.1797`
- mean silhouette local: `0.1696`

Maiores deltas de silhouette:

- `MORGEN`: delta `+0.1573`, contextual `0.2426`, local `0.0853`
- `WETTER`: delta `+0.0797`, contextual `0.3350`, local `0.2553`
- `DEUTSCH`: delta `+0.0774`, contextual `0.2578`, local `0.1804`
- `ABEND`: delta `+0.0608`, contextual `0.1784`, local `0.1176`
- `WIE`: delta `+0.0209`, contextual `0.4619`, local `0.4410`

Deltas negativos:

- `GUT`: delta `-0.0434`
- `LANG`: delta `-0.0754`
- `SEHEN`: delta `-0.0952`
- `RUHIG`: delta `-0.0996`

Leitura:

- a separacao media dos embeddings melhora pouco, mas no mesmo sentido da vantagem contextual;
- `MORGEN` concentra um ganho claro de organizacao interna;
- embeddings tambem revelam onde o contexto nao ajudou.

#### 27.15.4 Relatorio final `v5`

Artefatos:

- `artifacts/v5/report.json`
- `artifacts/v5/report.md`
- `artifacts/v5/v5_summary.json`

O relatorio final consolida:

- medias dos seed sweeps;
- deltas contextual vs local;
- top e bottom ganhos por glossa;
- comparacao de embeddings;
- melhor seed contextual;
- checkpoint contextual e checkpoint local pareado.

Conclusao da `v5`:

- a evidencia contextual e robusta nas seeds testadas;
- a vantagem nao e universal por glossa;
- a pipeline completa ainda e limitada por predicao de glossa, roteamento e pseudo-labels;
- mesmo assim, a hipotese central do projeto e suportada empiricamente no protocolo atual.

---

## 28. Interpretacao das metricas no projeto

Existe uma distinção critica entre duas tarefas:

- acertar a glossa
- acertar a desambiguacao

As metricas corretas sao:

- `gloss_accuracy`
  acerto da glossa.
- `sense_accuracy`
  acerto do sentido.
- `sense_macro_f1`
  macro-F1 da desambiguacao.

Quando a avaliacao usa config `gold_eval`, a cabeca de sentido recebe:

- glossa gold para roteamento

Entao:

- `gold sense_accuracy` e a qualidade da desambiguacao condicionada a glossa correta;
- isso separa erro de glossa do erro de sentido.

---

## 29. Exemplo de fluxo operacional real no PHOENIX 2014T

Pipeline completa executada no projeto:

1. importar corpus:
   - `import_phoenix2014t`
   - gera `data/phoenix2014t_tokens.jsonl`
2. induzir sentidos:
   - `induce_phoenix_senses`
   - gera `data/phoenix2014t_induced_tokens.jsonl`
3. preprocessar RGB:
   - `preprocess`
   - gera `data/phoenix2014t_induced_v2_96.preprocessed.jsonl`
4. opcionalmente extrair landmarks:
   - `extract_landmarks`
   - gera `data/phoenix2014t_induced_tokens.landmarks.jsonl`
5. preprocessar RGB + landmarks:
   - `preprocess`
   - gera `data/phoenix2014t_induced_landmarks_v2_96.preprocessed.jsonl`
6. treinar:
   - `train --config configs/phoenix2014t_v2_step3_triplet01.yaml`
7. avaliar:
   - `evaluate`
8. avaliar com glossa gold:
   - `evaluate` com config `*_gold_eval.yaml`
9. explicar uma amostra:
   - `explain --sample-id ...`

---

## 30. Hardware e ambiente de execucao

O projeto foi validado no ambiente local com GPU CUDA forte.

Pontos relevantes do ambiente operacional:

- PyTorch com CUDA instalado na `venv`
- execucao real em GPU NVIDIA moderna
- uso de `pin_memory` nos dataloaders quando em CUDA
- uso de batch sizes maiores nas versoes mais pesadas

O projeto tambem suporta CPU, o que e importante para testes sinteticos.

---

## 31. Diferenca entre capacidade suportada e capacidade efetivamente usada

E importante separar o que o codigo suporta do que foi realmente usado nos melhores resultados.

### 31.1 O que o codigo suporta

- RGB
- pose
- face
- hands
- cinemática
- BiLSTM
- Transformer
- TCN
- atencao temporal global
- atencao por stream
- cabeca global de sentido
- cabeca por glossa
- ablations automatizadas
- extracao automatica de landmarks
- sweeps sistematicos de contexto
- learning curves
- perturbacoes contrafactuais de inferencia
- seed sweeps pareados
- analise por glossa
- analise de calibracao
- analise de embeddings

### 31.2 O que foi usado no melhor resultado

Melhor resultado atual:

- `RGB-only`
- `resnet18` pretreinada
- `96x96`
- `BiLSTM`
- `legacy`
- `per_gloss_binary`
- `balanced sampler`
- `triplet = 0.1`

### 31.3 O que ainda nao e o melhor, mas ja existe

- multistream target attention real
- landmarks automaticos reais
- Transformer temporal
- pacote de diagnostico `v4`
- pacote consolidado `v5`

---

## 32. Principais limitacoes atuais

### 32.1 Ausencia de labels gold de sentido no PHOENIX

O maior limite cientifico do projeto hoje e:

- o corpus base nao traz anotacao semantica gold por token.

Logo, os resultados atuais medem desambiguacao sobre:

- sentidos induzidos automaticamente.

### 32.2 Landmarks automaticos sao ruidosos

Quando ativados de forma real:

- eles nao melhoraram a pipeline completa;
- possivelmente introduziram ruido demais para a arquitetura e hiperparametros atuais.

### 32.3 Falta ajuste fino especifico para multistream

A linha `v3` ainda precisa de tuning especifico para:

- pesos por modalidade;
- robustez a ausencia parcial de deteccoes;
- tratamento de cobertura desigual das maos;
- talvez gating modal ou dropout modal mais forte.

### 32.4 Sem anotacao linguistica humana final

O projeto prova mecanismos de engenharia e mostra evidencias contextuais, mas ainda nao fecha uma validacao linguistica final baseada em julgamento semantico humano.

### 32.5 Variancia e glossas pequenas

Algumas glossas do subset induzido tem poucos exemplos no teste, por exemplo `WIE`, `RUHIG`, `LANG` e `SEHEN`.

Consequencias:

- macro-F1 por glossa pode oscilar bastante;
- deltas positivos ou negativos em glossas pequenas devem ser interpretados com cautela;
- `SEHEN` aparece como caso negativo recorrente e precisa de auditoria.

### 32.6 Calibracao ainda pode melhorar

A `v4` mostrou:

- contextual predito com ECE `0.2276`;
- contextual gold-conditioned com ECE `0.0523`;
- local `v2fair` com ECE `0.4921`.

Logo, a calibracao melhora quando a glossa correta e usada, mas a pipeline fim-a-fim ainda e superconfiante em parte dos casos.

---

## 33. O que o projeto ja provou e o que ainda nao provou

### 33.1 O que ja foi demonstrado

- a pipeline completa funciona ponta a ponta;
- o corpus PHOENIX 2014T foi importado em nivel de token;
- foi possivel induzir um subset ambiguo util;
- o modelo contextual supera o local no protocolo derivado;
- melhorias puramente de engenharia elevaram fortemente a metrica;
- a cabeca binaria por glossa foi uma decisao correta em combinacao com encoder visual melhor;
- o multistream attention funciona tecnicamente;
- a extracao automatica de landmarks funciona tecnicamente;
- a explicabilidade mostra atencao e saliency coerentes.
- a `v4` mostrou que o ganho contextual aparece em curva de contexto, baselines, learning curve e perturbacoes;
- a `v5` mostrou vantagem contextual media sobre `3` seeds pareadas;
- a avaliacao gold-conditioned mostrou que a desambiguacao fica muito mais forte quando a glossa correta e usada para roteamento;
- a analise por glossa mostrou que o ganho e forte em `MORGEN`, `LAND`, `ABEND` e `WETTER`, mas nao universal.

### 33.2 O que ainda nao foi provado com rigor maximo

- que o mesmo gesto esta semanticamente desambiguado segundo gold humano no corpus oficial;
- que os landmarks automaticos melhoram o desempenho quando corretamente regularizados;
- que a arquitetura `v3` supera a `v2` com tuning adequado.
- que todas as glossas ambíguas se beneficiam de contexto;
- que a vantagem estatistica permanece em um numero grande de seeds ou em outro corpus;
- que pseudo-sentidos induzidos correspondem perfeitamente a sentidos humanos.

---

## 34. Caminho natural de continuidade

As proximas evolucoes mais coerentes, sem quebrar o trabalho existente, sao:

1. adicionar uma `v3.1` para controlar ruido multimodal;
2. explorar gating/modal dropout por stream;
3. usar cobertura dos landmarks como criterio de filtragem;
4. testar pesos menores para streams nao-RGB;
5. rodar sweep proprio para `v3`;
6. calibrar explicitamente a pipeline fim-a-fim;
7. auditar glossas problematicas como `SEHEN`;
8. aumentar o numero de seeds da comparacao contextual vs local;
9. se possivel, construir subconjunto com anotacao gold humana de sentido.

---

## 35. Mapa file-by-file do projeto

### 35.1 Configuracao

- `src/salembohm/config.py`

### 35.2 Dados e importacao

- `src/salembohm/data/schema.py`
- `src/salembohm/data/manifest.py`
- `src/salembohm/data/phoenix.py`
- `src/salembohm/data/sense_induction.py`
- `src/salembohm/data/video.py`
- `src/salembohm/data/landmarks.py`
- `src/salembohm/data/landmark_extraction.py`
- `src/salembohm/data/transforms.py`
- `src/salembohm/data/dataset.py`

### 35.3 Modelo

- `src/salembohm/models/modules.py`
- `src/salembohm/models/contextual.py`

### 35.4 Otimizacao e metrica

- `src/salembohm/losses.py`
- `src/salembohm/metrics.py`
- `src/salembohm/training.py`
- `src/salembohm/v4.py`
- `src/salembohm/v5.py`

### 35.5 Explicabilidade

- `src/salembohm/explainability.py`

### 35.6 CLIs

- `src/salembohm/cli/build_manifest.py`
- `src/salembohm/cli/import_phoenix.py`
- `src/salembohm/cli/import_phoenix2014t.py`
- `src/salembohm/cli/induce_phoenix_senses.py`
- `src/salembohm/cli/extract_landmarks.py`
- `src/salembohm/cli/preprocess.py`
- `src/salembohm/cli/train.py`
- `src/salembohm/cli/evaluate.py`
- `src/salembohm/cli/explain.py`
- `src/salembohm/cli/run_v4.py`
- `src/salembohm/cli/run_v5.py`

### 35.7 Utilitarios

- `src/salembohm/utils/io.py`
- `src/salembohm/utils/seed.py`

### 35.8 Testes

- `tests/conftest.py`
- `tests/test_data_pipeline.py`
- `tests/test_landmark_roundtrip.py`
- `tests/test_model.py`
- `tests/test_sense_induction.py`
- `tests/test_training.py`
- `tests/test_v4.py`
- `tests/test_v5.py`

---

## 36. Resumo final da arquitetura

Em uma frase:

O `SalemBohm` e um sistema modular de desambiguacao contextual de sinais em video, baseado em manifesto token-level, preprocessamento offline, dataset multimodal, modelo multitarefa com cabeca de glossa e cabeca de sentido, losses supervisionadas e contrastivas, avaliacao cientifica com bootstrap e explicabilidade por atencao e gradiente.

Em termos de engenharia, ele ja contem:

- ingestao real do PHOENIX 2014T;
- derivacao automatica de sentidos contextuais;
- preprocessamento reprodutivel de RGB e landmarks;
- arquitetura com baselines, `v2` e `v3`;
- treino completo em PyTorch;
- avaliacao formal;
- ablations;
- explicabilidade;
- automacao de landmarks;
- diagnosticos `v4` com curvas, perturbacoes, calibracao, gold gap, embeddings e estudos por glossa;
- pacote `v5` com seed sweeps pareados, agregacao per-gloss e relatorio final;
- testes sinteticos;
- resultados materializados em artefatos locais.

Em termos de ciencia, a melhor evidencia atual do projeto e:

- a linha contextual supera a linha local;
- a `v2` melhorou substancialmente a performance por engenharia pura;
- a `v3` multimodal ja funciona, mas ainda nao superou a `v2` no protocolo com pseudo-sentidos e landmarks automaticos;
- a `v4` reforca que a melhora vem de contexto util e de localizacao temporal correta do alvo;
- a `v5` mostra que o ganho contextual permanece em seeds pareadas, embora com variacao por glossa.

Este documento deve ser lido como a especificacao arquitetural integral do estado atual do projeto.
