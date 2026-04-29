# SalemBohm

Implementacao completa da pipeline descrita em `PlanoImplementacao.md` para desambiguacao semantica contextual de sinais em video.

## O que esta implementado

- tarefa token-level `V, [a,b] -> (glossa, sentido)` com manifest derivado por amostra;
- inducao binaria de sentidos contextuais em PHOENIX 2014T com auditoria por glossa;
- preprocessamento offline de RGB e landmarks;
- representacao multimodal com `RGB + pose + face + maos + mascara temporal do alvo`;
- encoder contextual configuravel (`BiLSTM`, `Transformer` ou `TCN`);
- pooling separado de contexto esquerdo, alvo e contexto direito;
- cross-attention alvo-contexto;
- treinamento multitarefa com cabecas de glossa e sentido;
- perda contrastiva por triplets para separar mesma forma e sentidos diferentes;
- baselines obrigatorios:
  - `local_only`
  - `context_only`
  - `target_context`
  - `left_context_only`
  - `right_context_only`
  - ablations `no_face`, `no_hands`, `no_left_context`, `no_right_context`
- metricas cientificamente adequadas:
  - accuracy
  - macro-F1
  - matriz de confusao
  - accuracy por item ambiguo
  - AUROC binario por glossa quando aplicavel
  - ECE
  - intervalos de confianca bootstrap
- rotinas de explicabilidade:
  - pesos de atencao temporal
  - saliency por gradiente no stream RGB
  - suite automatica de ablacoes
- testes sinteticos que exercitam dados, forward e treino ponta a ponta.

## Estrutura

- `src/salembohm/data`: manifest, preprocessamento, video, landmarks e dataset.
- `src/salembohm/models`: arquitetura multimodal contextual.
- `src/salembohm/losses.py`: perda multitarefa e contrastiva.
- `src/salembohm/metrics.py`: metricas e bootstrap.
- `src/salembohm/training.py`: treino, avaliacao e checkpointing.
- `src/salembohm/cli`: CLIs para construir manifest, preprocessar, treinar, avaliar e explicar.
- `configs`: configuracoes de exemplo para PHOENIX e microdataset de Libras.
- `tests`: suite sintetica.

## Instalacao

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

## Fluxo recomendado

1. Construir o manifest token-level a partir da curadoria:

```bash
.venv/bin/python -m salembohm.cli.build_manifest \
  --annotations data/phoenix_curated_tokens.jsonl \
  --output-manifest data/phoenix_derived_manifest.jsonl \
  --group-by sentence_id signer_id
```

Para o caso especifico do RWTH-PHOENIX-Weather 2014T, ha um importador dedicado para os `*.isolated.csv` oficiais:

```bash
.venv/bin/python -m salembohm.cli.import_phoenix \
  --dataset-root data/raw/phoenix-2014T \
  --output-manifest data/phoenix_tokens.jsonl
```

Para o corpus completo 2014T com alinhamentos por frame, o fluxo pratico e:

```bash
.venv/bin/python -m salembohm.cli.import_phoenix2014t \
  --dataset-root data/raw/phoenix-2014T \
  --alignments-root data/raw/phoenix-2014T-alignments/phoenix2014T-multi-stream-alignments \
  --output-manifest data/phoenix2014t_tokens.jsonl
```

1.1 Induzir o subconjunto ambiguo com dois sentidos por glossa:

```bash
.venv/bin/python -m salembohm.cli.induce_phoenix_senses \
  --manifest data/phoenix2014t_tokens.jsonl \
  --output-manifest data/phoenix2014t_induced_tokens.jsonl \
  --summary-path data/phoenix2014t_induced_tokens.summary.json
```

2. Preprocessar RGB/landmarks para arrays normalizados:

```bash
.venv/bin/python -m salembohm.cli.preprocess \
  --manifest data/phoenix2014t_induced_tokens.jsonl \
  --output-manifest data/phoenix_preprocessed_manifest.jsonl \
  --output-dir cache/phoenix_preprocessed
```

No PHOENIX, para evitar duplicar videos longos por token, o modo pratico e extrair clipes por sentenca ou por alvo:

```bash
.venv/bin/python -m salembohm.cli.preprocess \
  --manifest data/phoenix_tokens.jsonl \
  --output-manifest data/phoenix_tokens.preprocessed.jsonl \
  --output-dir cache/phoenix_tokens \
  --clip-mode sentence
```

3. Treinar:

```bash
.venv/bin/python -m salembohm.cli.train --config configs/phoenix_contextual.yaml
```

4. Avaliar e rodar ablacoes:

```bash
.venv/bin/python -m salembohm.cli.evaluate \
  --config configs/phoenix_contextual.yaml \
  --checkpoint artifacts/phoenix_contextual/best_model.pt \
  --output-dir artifacts/phoenix_contextual/eval \
  --run-ablations
```

5. Gerar explicabilidade de uma amostra:

```bash
.venv/bin/python -m salembohm.cli.explain \
  --config configs/phoenix_contextual.yaml \
  --checkpoint artifacts/phoenix_contextual/best_model.pt \
  --sample-id sample-001 \
  --output-dir artifacts/phoenix_contextual/explain
```

## Manifest esperado

Cada linha do manifest deve conter ao menos:

- `sample_id`
- `sentence_id`
- `split`
- `target_gloss`
- `sense_label`
- `start_frame`
- `end_frame`
- `num_frames`
- `fps`

Campos opcionais, mas suportados:

- `signer_id`
- `context_template`
- `video_path`
- `rgb_path`
- `landmarks_path`
- `metadata`

`metadata` pode carregar, por exemplo:

- `bbox` para recorte do articulador;
- `hand_occlusion`;
- identificadores auxiliares de template/contexto.

## Observacoes metodologicas

- O treinamento monitora `sense_macro_f1`, e nao apenas loss.
- O split e pensado para respeitar `sentence_id` e outros grupos para evitar vazamento.
- A perda contrastiva so gera triplets validos quando ha, no batch, mesma glossa com sentidos distintos.
- O preprocessamento de landmarks assume que a deteccao de pose/face/maos ja foi feita externamente; esta base implementa normalizacao, interpolacao e cinemática.

## Testes

```bash
PYTHONPATH=src .venv/bin/pytest
```
