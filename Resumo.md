# Resumo das Configuracoes do V4

Este arquivo explica o que cada nome curto do ranking significa na pratica.

- As metricas `F1 / Acc` abaixo se referem a `sense_macro_f1 / sense_accuracy` no split `test`.
- Quando a mesma configuracao aparece tambem no ranking `gold-conditioned`, a descricao continua a mesma; muda apenas a forma de avaliacao, usando glossa gold no roteamento da cabeca de sentido.
- As condicoes de treino alteram a forma como o modelo e/ou o dataset sao usados durante treinamento e teste.
- As perturbacoes de inferencia usam o melhor checkpoint limpo da `v2` e alteram apenas a entrada na avaliacao, sem retreino.

## Condicoes Treinadas

- **context_2p0s** (`0.6342 / 0.7423`): modelo `target_context` com `context_mode=window` e janela de `2.0s` a esquerda e `2.0s` a direita do alvo. Foi a melhor versao da curva de contexto e mostrou o ponto de saturacao do contexto local.
- **context_3p0s** (`0.6342 / 0.7423`): mesma ideia de `context_2p0s`, mas ampliando a janela para `3.0s` em cada lado. Nesta base, ficou empatado com `2.0s`, o que sugere que contexto extra nao trouxe ganho adicional.
- **sentence_truncated** (`0.6342 / 0.7423`): modelo `target_context` sobre a sentenca inteira, com truncamento por `max_frames`. E a versao "sentenca completa" da curva de contexto.
- **target_context** (`0.6342 / 0.7423`): baseline principal da `v2`, em que o modelo usa simultaneamente o alvo e o contexto. No setup base ele opera sobre a sentenca truncada.
- **with_target_mask** (`0.6342 / 0.7423`): mesma melhor `v2`, com `model.use_target_mask=True`. O modelo recebe uma marcacao explicita de onde esta o token-alvo no clip.
- **100pct contextual** (`0.6342 / 0.7423`): ponto final da learning curve contextual. E o melhor modelo contextual treinado com `100%` do conjunto de treino.
- **left_1_right_2s** (`0.5935 / 0.6907`): versao assimetrica com `1.0s` a esquerda e `2.0s` a direita, ainda em modo `target_context`. Mede um regime com pouco historico e mais look-ahead.
- **context_1p0s** (`0.5931 / 0.6529`): contexto simetrico curto de `1.0s` para cada lado. Mostra que contexto imediato ja ajuda bastante, mas ainda abaixo de `2.0s`.
- **left_1_right_1s** (`0.5931 / 0.6529`): mesma janela curta de `1.0s/1.0s`, dentro do sweep esquerda/direita. Serve como referencia balanceada para comparar janelas assimetricas.
- **left_2_right_0s** (`0.5833 / 0.6495`): usa o alvo mais `2.0s` de historico a esquerda e nenhum contexto a direita. Mostrou que o passado local e muito forte neste protocolo.
- **075pct contextual** (`0.5757 / 0.7010`): modelo contextual treinado com `75%` das sentencas de treino. E um ponto intermediario da learning curve.
- **left_2_right_1s** (`0.5676 / 0.6632`): usa `2.0s` a esquerda e `1.0s` a direita. Testa se um historico mais longo continua ajudando quando ha um pouco de futuro.
- **without_target_mask** (`0.5668 / 0.6495`): mesma melhor `v2`, mas com `model.use_target_mask=False`. O clip continua o mesmo, mas o modelo deixa de receber a marcacao explicita do alvo.
- **context_0p5s** (`0.5646 / 0.6598`): alvo mais apenas `0.5s` de contexto em cada lado. Foi o primeiro degrau da curva de contexto e ja deu um salto grande sobre `target_only`.
- **050pct contextual** (`0.4935 / 0.5773`): modelo contextual treinado com metade do treino. Mede eficiencia de dados do modelo com contexto.
- **075pct local** (`0.4508 / 0.4605`): modelo `local_only` treinado com `75%` do treino. E o contraponto local para o ponto `075pct contextual`.
- **left_0_right_2s** (`0.4448 / 0.4880`): usa o alvo mais `2.0s` somente a direita, com `baseline_mode=right_context_only`. Foi a pior configuracao do sweep assimetrico, indicando que o futuro sozinho e fraco aqui.
- **local_only** (`0.4375 / 0.4364`): baseline local formal. O modelo recebe o clip, mas a arquitetura so usa a regiao do alvo, ignorando o contexto na agregacao.
- **100pct local** (`0.4375 / 0.4364`): ponto final da learning curve local. E o equivalente do `local_only` com `100%` do treino.
- **025pct contextual** (`0.3653 / 0.4811`): modelo contextual com `25%` do treino. Mostra que a vantagem contextual ja aparece cedo.
- **050pct local** (`0.2771 / 0.2646`): modelo local treinado com metade do treino. Serve para comparar com `050pct contextual`.
- **010pct contextual** (`0.2495 / 0.3643`): modelo contextual treinado com `10%` do treino. Mesmo em regime pequeno, ainda superou o local correspondente.
- **target_only** (`0.2345 / 0.2027`): condicao extrema da curva de contexto. Usa `baseline_mode=local_only` e recorta o clip para o alvo sem contexto lateral.
- **025pct local** (`0.2088 / 0.2474`): modelo local com `25%` do treino.
- **010pct local** (`0.1645 / 0.2612`): modelo local com `10%` do treino. Foi o ponto mais fraco da learning curve local.
- **context_only** (`0.1222 / 0.1821`): baseline em que o modelo nao usa uma via focada no alvo; trata o clip inteiro como contexto generico. Foi util para mostrar que contexto sozinho nao fecha a pipeline fim-a-fim.

## Perturbacoes de Inferncia

- **target_shrink_1** (`0.5896 / 0.6942`): encolhe a faixa marcada como alvo em `1` frame de cada lado. Mede sensibilidade a uma segmentacao um pouco mais apertada.
- **target_mask_center_only** (`0.4939 / 0.5498`): mantem apenas o frame central do alvo como marcado. Testa se uma localizacao super-resumida ainda ajuda.
- **target_shift_minus_2** (`0.4839 / 0.6564`): desloca a faixa do alvo `2` frames para tras. Simula erro temporal pequeno para a esquerda.
- **target_expand_2** (`0.4771 / 0.7010`): dilata a faixa do alvo em `2` frames para cada lado. Mede robustez a uma anotacao temporal mais larga.
- **target_mask_dilated** (`0.4771 / 0.7010`): mantem a mesma ideia de dilatacao do alvo, expandindo a marcacao em torno do span original.
- **context_swap_same_gloss** (`0.4468 / 0.4433`): preserva o alvo, mas troca o contexto por outro exemplo da mesma glossa dentro do batch. Testa se o modelo aceita qualquer contexto lexicalmente parecido.
- **context_swap_other_sense** (`0.4122 / 0.3368`): preserva o alvo e tenta trocar o contexto por outro exemplo da mesma glossa, mas de outro sentido. E a versao mais forte do teste contrafactual.
- **occlusion_right** (`0.4118 / 0.5464`): oculta o terco direito do frame. Mede dependencia espacial do lado direito da imagem.
- **target_shift_plus_2** (`0.3977 / 0.4914`): desloca a faixa do alvo `2` frames para frente. Simula erro temporal pequeno para a direita.
- **context_shuffle** (`0.3808 / 0.4192`): troca o contexto por contexto embaralhado de outros exemplos do batch, sem preservar compatibilidade semantica.
- **occlusion_top** (`0.3719 / 0.4880`): oculta o terco superior do frame. Testa perda de pistas faciais e de cabeca.
- **occlusion_center** (`0.3540 / 0.5189`): oculta a regiao central do frame.
- **occlusion_left** (`0.3364 / 0.4158`): oculta o terco esquerdo do frame.
- **occlusion_bottom** (`0.2677 / 0.3952`): oculta o terco inferior do frame. Foi uma das perturbacoes espaciais mais danosas, sugerindo grande uso da regiao das maos/tronco inferior.
- **target_shift_minus_4** (`0.2633 / 0.4570`): desloca a faixa do alvo `4` frames para tras. Simula erro temporal maior.
- **context_zero** (`0.2619 / 0.3436`): zera completamente o contexto nao-alvo. E a forma mais direta de perguntar quanto do desempenho vem do contexto.
- **target_shift_plus_4** (`0.2260 / 0.2990`): desloca a faixa do alvo `4` frames para frente. Foi ainda pior do que `-4`, indicando assimetria temporal no erro de alinhamento.
- **target_mask_zero** (`0.0801 / 0.2474`): remove completamente a marcacao do alvo. E a perturbacao mais severa, usada para mostrar que o modelo depende fortemente da localizacao explicita do token.

## Observacao Final

- Configuracoes como `context_2p0s`, `target_context`, `with_target_mask` e `100pct contextual` tiveram o mesmo resultado, mas nao sao identicas: elas vieram de familias experimentais diferentes e medem hipoteses diferentes.
- O mesmo vale para `local_only` e `100pct local`: numericamente coincidem, mas um e baseline formal e o outro e o ponto final da learning curve local.
- Os resultados completos e os rankings estao em [artifacts/v4/v4_overview.md](/home/murilo/Documentos/SalemBohm/artifacts/v4/v4_overview.md) e [artifacts/v4/v4_overview.json](/home/murilo/Documentos/SalemBohm/artifacts/v4/v4_overview.json).
