# CLAUDE.md — orientações para qualquer sessão do Claude neste repositório

Projeto Final de Ciência de Dados (UFES, IDS-T2). Equipe: Débora Azevedo, Guilherme Moraes e Matheus Goldner.
Leia este arquivo inteiro antes de mexer em código. Mantenha-o atualizado quando a estrutura ou as regras mudarem.

## 1. O projeto

**Objetivo:** analisar como hábitos alimentares, histórico familiar, atividade física e demografia se relacionam com o nível de
IMC (índice de massa corporal) e treinar/comparar classificadores de nível de IMC (6 classes OMS e 3 classes clínicas).

**Mudança de base (decisão da equipe):** o PDF da proposta usava o dataset UCI "Estimation of Obesity Levels" (2.111 registros,
77% sintéticos via SMOTE). Foi **trocado** pelo **NHANES (CDC/EUA)**, ciclos 2007–2018, ~32,6 mil adultos reais. O restante do plano
do PDF continua valendo, com uma exceção: a etapa "separar dados sintéticos dos reais" deixa de existir (NHANES é pesquisa real).

**Metodologia de modelagem (decisão da equipe, implementada em `evaluation/`):**
1. **Nenhuma seed em lugar nenhum** (divisão, modelos): `random_state` nunca é passado (fica `None`). Não reintroduza.
2. **Divisão única** (`obesity split`): 30% de teste sorteados (aleatório, NÃO estratificado) e K-fold k=5 (aleatório, não estratificado)
   nos 70% de treino. Sorteada UMA vez, salva em `data/splits/split.csv` (SEQN → partição/fold) e usada por TODOS os experimentos.
   `save_split` se recusa a sobrescrever; cada resultado guarda o `split_hash` e a análise recusa misturar divisões.
3. **Pré-processamento** (imputação, one-hot e **StandardScaler**) ajustado só no treino de cada fold, salvo e aplicado na validação.
   No fim, a melhor configuração de cada modelo (maior F1 macro médio nos 5 folds) é retreinada nos 70% com novo pré-processamento
   ajustado só neles, e avaliada uma única vez nos 30% de teste (valores fora da faixa do treino no teste são esperados).
4. **Alvo: `Target_3`** (3 classes). Modelos: Dummy (chute uniforme), KNN, Random Forest, SVM, MLP (scikit-learn) e rede neural densa
   em PyTorch (`neural_net`: batch norm, dropout, AdamW, parada antecipada restaurando os melhores pesos) e ResNet tabular em PyTorch
   (`resnet`, Gorishniy et al. 2021: arquitetura fixa em `estimators.RESNET_FIXED`; a grade varia otimizador AdamW/RAdam/SGD-Nesterov,
   inicialização padrão/Kaiming/Xavier, warmup e scheduler constante/cosseno/platô); grade em `models/grids.py`.
   **Baterias por conjunto de variáveis** (`spec.FEATURE_SETS`, opção `--features` em `cv`/`test`/`analyze`): cada conjunto repete a
   grade inteira, com a MESMA divisão, em pastas próprias (`data/experiments/<conjunto>/`, `reports/experiments/<conjunto>/`).
   `full` = todas as 55 variáveis (bateria original); `controllable` = 39 variáveis que a pessoa controla (alimentação, atividade física,
   sono, tabaco/álcool; fora demografia, histórico familiar, condições médicas, saúde mental, plano de saúde e `DR1DRSTZ`).
   Novo conjunto = entrada em `spec.FEATURE_SETS` (nunca lista de colunas fora da spec).
   **Baterias por tarefa (alvo)** (`targets.TARGET_TASKS`, opção `--target` em `cv`/`test`/`shap`/`shap-plots`/`analyze`): `3` (padrão,
   3 classes clínicas; mantém os nomes `full`/`controllable`), `6_extremes` (só Insufficient_Weight × Obesity_III), `6_four`
   (Insufficient_Weight, Normal_Weight, Obesity_II, Obesity_III) e `6` (as 6 classes OMS). Bateria = `<conjunto>__<tarefa>`
   (`experiments.battery_name`, ex.: `full__6_extremes`). MESMA divisão: as pessoas das classes fora da tarefa só saem; partição e
   fold de quem fica não mudam. Classes viram 0..k-1 na ordem do IMC (QWK trata classes não vizinhas no IMC como vizinhas).
   Com poucas classes desbalanceadas o chute uniforme não dá 1/k de F1: em `6_extremes` (393 abaixo do peso × 1.690 obesos III
   no treino) o Dummy fica em ~0,46.
5. **Análise:** validação cruzada (5 folds) → boxplots seaborn (intra-modelo: configs de um modelo; inter-modelo: melhor config de cada
   modelo), Friedman e Wilcoxon pareado com Holm (com 5 folds o Wilcoxon bilateral nunca fica abaixo de p = 0,0625).
   Teste (UM resultado por modelo, sem folds: nada de boxplot nem intervalo) → F1 macro direto de cada modelo, matrizes de confusão
   (% da classe real) e McNemar exato par a par com Holm (`test_f1.png`, `test_confusion.png`, `tables/test_*.csv`).
6. **Acordo: o teste (30%) é usado UMA única vez, no fim do pipeline inteiro.** Usá-lo para comparar, ajustar ou escolher qualquer coisa
   é overfitting indireto. Toda decisão (configurações, modelos, grade) sai só da validação cruzada. `obesity test` recusa rodar enquanto
   faltar alguma configuração da grade e, depois de concluído, grava `data/experiments/<conjunto>/test/test_done.json` e passa a recusar sempre (uma trava por bateria).
   Nunca contorne essa trava, nem leia/inspecione as linhas de teste em análises exploratórias, sem pedido explícito da equipe.
7. **SHAP na direção do IMC** (`shap_imc_<modelo>.png`, seaborn): SHAP da classe de IMC ESPERADA (Σ índice da classe × SHAP da classe,
   válido porque o SHAP é aditivo); x = valor (positivo = empurra para IMC maior), y = variáveis; cor = VALOR DA PRÓPRIA VARIÁVEL
   (`style.VALUE_CMAP`, azul baixo -> vermelho alto): frio à esquerda e quente à direita = relação direta com o IMC; o inverso, inversa.
   `explain.color_values` recodifica antes de colorir (binárias 1=Sim -> alto; DBQ700 invertida: alto = dieta mais saudável; SMQ040:
   alto = fuma mais; DIQ010: não < limítrofe < sim) e deixa cinza as sem ordem (sexo, raça, estado civil, DR1DRSTZ) e os ausentes.
   O cinza é mostrado à parte em `shap_cat_<modelo>.png` (`explain.category_panels`): um painel por variável do top 20 que seja sem
   ordem ou tenha ≥ 5% de ausentes, com o SHAP por categoria (rótulo do codebook; "com valor"/"sem resposta") e a média de cada uma.
   Para o modelo, nominal = one-hot e ausente = imputação + coluna indicadora, por isso não cabem na escala baixo -> alto.
   No SVM a saída é a classe prevista (one-hot), então a escala é maior que a dos modelos com probabilidade: não compare escalas.
8. **SHAP** (`obesity shap`, pedido da equipe; `evaluation/explain.py`): explica os modelos FINAIS já avaliados (exige `test_done.json`),
   em 1.000 pessoas do teste com fundo de 100 do treino, sem treinar nem escolher nada. `PermutationExplainer` sobre o pipeline inteiro,
   então a importância sai nas variáveis da spec (não nas colunas de one-hot). Saída: probabilidade; no SVM (treinado sem
   probabilidades), a classe prevista em one-hot. Dummy fica de fora. Custo ~2 s/pessoa somando os 6 modelos (o KNN é metade).
Ideias para depois: técnicas fora do escopo da disciplina (gradient boosting), validação temporal por ciclo, ablação por grupo.

**Regra central anti-vazamento:** o rótulo é calculado do IMC = peso/altura². Portanto **`BMXBMI`, `BMXWT` e `BMXHT` nunca entram
em X**. Peso+altura servem só como modelo "teto" de referência (`Dataset.X_ceiling`) — o piso é um `DummyClassifier`.

## 2. Princípios de engenharia (obrigatórios)

1. **Tudo em módulos Python (`.py`), nunca em notebooks.** Notebooks (`.ipynb`) não são código do projeto. `Teste_Dados_2.ipynb`
   é o playground legado: serve de referência histórica, não deve ser estendido nem importado.
   Exceção pedida pela equipe: `experimentos.ipynb` é a versão autocontida e simplificada do projeto para entrega (não importa o
   pacote; Dummy, RF, SVM e MLP; 5 experimentos; divisão própria em `data/notebook/divisao.csv`). Mudou a metodologia ou os dados? Atualize-o também.
2. **Altamente modular e fácil de manter:** um módulo = uma responsabilidade; funções pequenas e puras quando possível
   (recebem DataFrame, devolvem DataFrame); sem estado global; sem caminhos escritos "na mão" (use `obesity.paths`).
3. **Spec declarativa como fonte única de verdade:** quais ciclos/módulos/variáveis usamos, tipo, grupo temático, papel e códigos
   especiais vivem em `src/obesity/data/spec.py`. Não replique listas de colunas em outros arquivos.
4. **Etapas idempotentes:** rodar de novo não deve quebrar nem duplicar nada. **Sem seed** (decisão da equipe): a aleatoriedade não é fixada;
   a reprodutibilidade vem de salvar o que foi sorteado (a divisão) e o que foi treinado (modelos, predições, configs), não de refazer.
5. **Dados nunca vão para o git:** `data/` e `reports/` são gerados (veja `.gitignore`). Quem clona roda `obesity all`.
6. **Testes** em `tests/` (pytest). Lógica nova de dados/features/modelagem vem com teste. Os unitários são offline; os que precisam de
   `data/` são pulados se ele não existir.
7. **Nenhuma estatística ajustada no conjunto inteiro antes do K-fold.** Imputação, escalonamento, codificação e seleção de
   variáveis ficam em `sklearn.Pipeline` ajustado **dentro de cada fold**. `data/features.py` só faz transformações determinísticas linha a linha.
8. **Idioma:** identificadores em inglês; docstrings, comentários, logs, relatórios e documentação em português (pt-BR).
9. **Gráficos:** seguir `src/obesity/viz/style.py` (paleta validada; mesma cor para a mesma classe em todo gráfico; grade discreta;
   sem eixo duplo). Gráficos são funções puras que recebem dados e devolvem `Figure`; salvar/montar HTML é com `report.py`.
   **Dois temas (claro/escuro):** nunca escreva cor fixa em `plots.py`; use os atributos de `style` (`st.INK`, `st.BLUE`, `st.CLASS6_COLORS`...), que valem
   para o tema ativo (`with st.use_theme("dark"):`). Cor nova = entrada nos dois `Theme` de `style.THEMES`, validada com
   `validate_palette.py` contra a superfície de cada tema (no escuro a rampa ordinal inverte a âncora: mais claro = mais).
   O relatório embute as duas versões de cada figura (`_figure(lambda: plots.x(df), ...)`) e o CSS mostra a do tema ativo.

## 3. Estrutura do repositório

```
IDS-T2/
├── CLAUDE.md / README.md / pyproject.toml / .gitignore
├── Teste_Dados_2.ipynb          playground legado (somente referência)
├── experimentos.ipynb           notebook autocontido de entrega (download → experimentos → SHAP), executado em ordem
├── src/obesity/                 pacote Python (instalado com `pip install -e .`)
│   ├── paths.py                 TODOS os caminhos (ROOT, data/, reports/, artefatos)
│   ├── cli.py, __main__.py      comando `obesity <download|build|report|explain|all>`
│   ├── data/                    camada de dados (pipeline linear, um módulo por etapa)
│   │   ├── spec.py              ciclos, módulos, variáveis (tipo/grupo/papel/códigos especiais), derivadas
│   │   ├── download.py          baixa .xpt e .htm do CDC -> data/raw (cache, retry, escrita atômica)
│   │   ├── load.py              lê .xpt, normaliza zeros do SAS, merge por SEQN, tabela de cobertura
│   │   ├── clean.py             códigos especiais -> NaN; filtro da população (funil)
│   │   ├── features.py          atributos derivados (sono, minutos semanais, % de macros, PHQ-9)
│   │   ├── targets.py           IMC -> Target_6 / Target_3 (categóricas ordenadas)
│   │   ├── codebook.py          dicionário de dados do CDC (parse do .htm), auditoria de códigos, `explain`
│   │   ├── audit.py             perfil das variáveis, % ausente por ciclo, checagens de domínio
│   │   ├── build.py             orquestra tudo e grava data/processed/*
│   │   └── dataset.py           `load_dataset()` -> X, y6, y3, X_ceiling, meta (barreira anti-vazamento)
│   ├── viz/                     style.py (temas claro/escuro) · plots.py (gráficos) · report.py (HTML autocontido)
│   │                            experiment_figures.py (boxplots dos experimentos nos dois temas)
│   ├── models/                  preprocessing.py (imputação/one-hot por `spec.kind` + StandardScaler) · device.py (GPU?)
│   │                            estimators.py (Dummy, KNN, RF, SVM, MLP, rede neural; sem seed) · grids.py (configurações testadas)
│   │                            neural_net.py (MLP e ResNet tabular em PyTorch, interface sklearn; warmup/scheduler à mão)
│   └── evaluation/              split.py (divisão única) · metrics.py · experiments.py (CV nos folds salvos, treino final)
│                                stats.py (Friedman, Wilcoxon+Holm, McNemar) · analysis.py (tabelas) · explain.py (SHAP)
├── tests/                       pytest
├── data/                        (gerado, fora do git)
│   ├── raw/nhanes/<ciclo>/      <MODULO>_<sufixo>.xpt e .htm — cópia fiel do CDC (~250 MB)
│   ├── processed/               nhanes_adults.parquet, codebook.json, coverage.csv, build_log.json
│   ├── splits/                  split.csv (SEQN -> train/test e fold) + split_info.json   ← sorteado UMA vez, não apagar
│   └── experiments/<conjunto>/  (full | controllable)
│                                cv/<modelo>/<config>/{config.json, fold_<k>/{preprocessor,model}.joblib, predictions.parquet, metrics.json}
│                                test/<modelo>/<config>/ (o mesmo, treino 70% → teste 30%)
│                                shap/<modelo>.{parquet,json} (valores de SHAP no teste, formato longo + amostras usadas)
└── reports/                     (gerado) data_overview.html + figures/{light,dark}/*.png
                                 experiments/<conjunto>/{tables/*.csv, figures/{light,dark}/{cv_<modelo>,models,shap_<modelo>}.png}
```

**Onde colocar código novo:** modelos/pipelines em `src/obesity/models/`; CV, métricas e testes estatísticos em
`src/obesity/evaluation/`; scripts de experimento como subcomandos novos em `cli.py` (chamando funções dos módulos, sem lógica própria).
Novos gráficos: função em `viz/plots.py`, e uso em `viz/report.py` (ou novo relatório em `viz/`).

## 4. Comandos

```bash
uv venv .venv && uv pip install -e ".[dev]"      # ou: python -m venv .venv && pip install -e ".[dev]"
.venv/bin/obesity all             # download + build + report (menos de 1 min; baixa ~250 MB na 1ª vez)
.venv/bin/obesity download        # só baixa (pula o que já existe; --force refaz)
.venv/bin/obesity build           # raw -> data/processed/ (--keep-pregnant, --no-download, --force)
.venv/bin/obesity report          # gera reports/data_overview.html
.venv/bin/obesity explain DBQ700  # rótulo, pergunta e códigos oficiais de uma variável
.venv/bin/obesity split           # UMA vez: sorteia teste 30% + 5 folds (sem seed); recusa se já existir
.venv/bin/obesity cv              # todas as configs de models/grids.py nos 5 folds (--models svm mlp, --device, --force); pula as feitas
.venv/bin/obesity test            # UMA vez, no fim: melhor config de cada modelo, treino 70% -> teste 30% (trava: grade completa; não repete)
.venv/bin/obesity analyze         # boxplots + Friedman/Wilcoxon; teste: F1, confusão, McNemar -> reports/experiments/<conjunto>/
.venv/bin/obesity shap            # SHAP dos modelos finais no teste -> figures/shap_<modelo>.png, tables/shap_importance.csv (--rows, --background)
.venv/bin/obesity shap-plots      # só redesenha shap_imc_<modelo>.png (seaborn) a partir dos valores gravados, sem recalcular
                                  # cv/test/shap/analyze: --features full|controllable (padrão full)
.venv/bin/python -m pytest -q
```

Modelagem: `pip install -e ".[modeling]"` (scikit-learn, seaborn). GPU NVIDIA: `pip install -e ".[modeling,gpu]"` (cuML/RAPIDS, `cuml-cu12`).
`--device auto` (padrão) põe o SVM na GPU se o cuML estiver instalado (KNN, floresta e MLP ficam na CPU, mais rápidos aqui);
SHAP: `pip install -e ".[explain]"`. `--device gpu` sem GPU dá erro (não cai em silêncio para a CPU).
Rede neural: PyTorch (extra `nn`). **Instale a versão cu129** (`uv pip install torch --index-url https://download.pytorch.org/whl/cu129`):
o `pip install torch` padrão traz CUDA 13 e troca `cuda-bindings`/`cuda-toolkit` 12.9 do cuML. A rede usa a GPU se o torch enxergar CUDA.

Em código de modelagem, **sempre** obtenha os dados por `obesity.data.dataset.load_dataset()`.

## 5. Como estender a base

- **Nova variável de módulo já usado:** acrescente uma linha em `spec.VARIABLES` (`_v(nome, módulo, grupo, tipo, papel, codes)`), com os
  `missing_codes` (Refused/Don't know/top-codes). `obesity build` audita esses códigos contra o codebook oficial e avisa se errou.
- **Novo módulo NHANES:** inclua suas variáveis em `spec.VARIABLES` e a descrição em `spec.MODULE_LABELS`; download e merge são automáticos.
- **Nova feature derivada:** função em `data/features.py` + entrada em `spec.DERIVED` (com `description`) + teste em `tests/test_features.py`.
- **Novo ciclo:** `spec.CYCLES` (confirme que os módulos mantêm nomes/códigos; a auditoria do build ajuda). 2019–2020 e 2021+ ficaram de fora de propósito.

## 6. Decisões de dados já tomadas (e por quê)

- **Ciclos 2007–2018, adultos ≥ 20 anos, IMC medido, não gestantes** (`RIDEXPRG != 1`). Sem filtro de gestantes a base tem 32.939 linhas
  (idêntico ao playground); com o filtro, 32.569. O funil fica em `data/processed/build_log.json`.
- **Alvos:** `Target_6` = Insufficient_Weight, Normal_Weight, Overweight, Obesity_I/II/III; `Target_3` = Normal_or_Under, Overweight, Obesity
  (faixas OMS, intervalo `[a, b)`). Categóricas **ordenadas** (úteis para métricas ordinais como QWK).
- **Sono:** `SLD010H` (2007–2014) e `SLD012` (2015–2018) viram `SLEEP_HRS`.
- **Top-codes 5555/6666** (`DBD895/900`, `DBD905/910`) viram NaN, como os códigos Refused/Don't know.
- Cada variável tem um **grupo temático** (`spec.GROUP_LABELS`): demografia, hábitos alimentares, nutrientes, atividade física, sono, saúde mental,
  histórico familiar, condições médicas, tabaco/álcool, acesso à saúde. Foi pensado para **ablação por grupo** (quais grupos carregam sinal).

## 7. Armadilhas conhecidas (não regredir)

- **Zero do SAS:** `.xpt` entrega 0 como `5.4e-79`. `load.normalize_sas_zeros` corrige na leitura; sem isso `== 0` e `.replace(0, nan)` falham em silêncio.
- **Códigos 1=Sim / 2=Não** (CDC): em correlações/modelos lineares o sinal fica "invertido". Não interprete binárias como se 1 fosse "presente".
- **`DBQ197` usa 7/9** para Refused/Don't know (não 77/99, como o playground fazia). Sempre confira códigos com o codebook (`obesity explain VAR`).
- **NaN ≠ falta de dado:** `SMQ040` (só quem fumou) e `ALQ130` (só quem bebe) têm NaN estrutural (skip pattern); `BPQ080` tem ~30% de NaN em 2007–2010.
- **Causalidade reversa:** `BPQ020`, `BPQ080`, `DIQ010`, `MCQ010` (grupo `condicoes_medicas`) podem ser consequência do peso, não hábito.
- **Amostra complexa:** percentuais são da amostra (sem pesos amostrais `WTMEC2YR`), não da população dos EUA.
- **Colinearidade:** os nutrientes `DR1T*` são fortemente correlacionados entre si; atenção em modelos lineares/importância de variáveis.
- **Deriva temporal:** a obesidade tende a subir entre os ciclos (36,5% → 41,8%); relevante para validação por tempo.
- O `pandas.corr(method="spearman")` exige `scipy` (já é dependência).
- **SVM: GPU sim, e em float32.** O `SVC` do scikit-learn leva 35–90 s por fold; o cuML, 0,4–7 s (mesma estratégia um-contra-um,
  acurácia igual a ±0,002). A RTX 5090 é muito lenta em float64: `make_estimator` converte para float32 na GPU (SVM linear: 48,6 s → 6,7 s por fold).
- **GPU não acelera o treino da floresta aqui:** a matriz de treino tem ~13 MB (26 mil × 125), então a VRAM (32 GB na RTX 5090 da equipe) fica quase toda ociosa e
  a cuML perde para o `RandomForestClassifier` em CPU de 16 núcleos (~5,0 s vs ~2,4 s por fold, 500 árvores; mesmas métricas). A GPU só ganha na inferência (~2 ms vs ~130 ms).
  Quando a GPU compensar: florestas/boosting bem maiores, busca de hiperparâmetros, ou dados maiores. Meça antes de assumir.
- **cuML:** exige matriz densa (`build_preprocessor` já usa `sparse_threshold=0`); `output_type="numpy"` é necessário para os scorers do sklearn; `n_streams=1` treina ~2,4x
  mais devagar e, com `random_state` fixo (medido antes da regra "sem seed"), os resultados com `n_streams` 1..32 foram idênticos nos testes. O aviso do Treelite (4.7 vs 4.8) é inofensivo e é silenciado.

## 8. Estado atual e próximos passos

**Feito:** pipeline de dados completo e testado, relatório HTML de exploração, CLI, testes. Infraestrutura de experimentos (metodologia da seção 1):
divisão única sorteada em 2026-12-04 (`split_hash` 58cee92ca1c3: 22.798 treino em 5 folds, 9.771 teste), executor da CV, treino final, Friedman/Wilcoxon,
análise do teste (McNemar, confusão) e boxplots. `reports/cv/random_forest_y3.csv` é obsoleto (K-fold estratificado na base inteira, com seed): não usar.
Grade fechada (108 configs, 7 modelos) e **teste usado em 2026-12-04 19:22** (`test_done.json`). F1 macro no teste: rede neural 0,507,
SVM 0,502, ResNet 0,501, RF 0,489, MLP 0,488, KNN 0,465, Dummy 0,336 (validação: 0,505 / 0,502 / 0,507 / 0,492 / 0,495 / 0,472 / 0,332).
Rede neural, SVM e ResNet empatam no teste (McNemar com Holm); as técnicas de treino da ResNet mudaram ≤ 0,002 o F1 médio.
Essa é a bateria `full` (artefatos movidos para `data/experiments/full/` e `reports/experiments/full/` em 2026-12-04).
**Bateria `controllable`** (39 variáveis de hábitos): CV completa em 2026-12-04 (108 configs); F1 macro na validação: ResNet 0,434, rede neural 0,431,
MLP 0,426, SVM 0,422, RF 0,420, KNN 0,396, Dummy 0,333 (cerca de 0,07 abaixo de `full`). Teste dela **ainda não usado** (aguarda decisão da equipe).
**Baterias de 6 classes** (`full`, 55 variáveis; CV completa em 2026-12-06, 108 configs cada; teste ainda NÃO usado). F1 macro na
validação (melhor config): `full__6_extremes` ResNet 0,776, rede neural 0,775, SVM 0,759, MLP 0,757, RF 0,743, KNN 0,645, Dummy 0,457;
`full__6_four` ResNet 0,402, rede 0,396, MLP 0,388, SVM 0,385, RF 0,358, KNN 0,323, Dummy 0,212; `full__6` ResNet 0,270, rede 0,264,
MLP 0,256, SVM 0,255, RF 0,223, KNN 0,212, Dummy 0,147. Nas três, ResNet ≈ rede neural (empate) > MLP ≈ SVM > RF > KNN.
**SHAP da bateria `full`** (2026-12-04, 1.000 pessoas do teste, ~25 min, o KNN leva metade): nos 6 modelos o topo é BPQ020 (hipertensão), RIDRETH1 (raça),
DBQ700 (autoavaliação da dieta), sexo, idade, SMQ040 e DIQ010. O SVM explica a classe prevista (0/1), então a escala dele é ~2,5× maior: compare a ORDEM
entre os modelos, não o valor. No SVM, 1 das 1.000 pessoas não fecha a aditividade (fronteira de decisão em float32 na GPU, a classe muda com o lote).
**Próximo:** modelo-teto (peso+altura,
`Dataset.X_ceiling`), importância de variáveis (preferir permutação: nutrientes são colineares), gradient boosting, validação temporal por ciclo.
