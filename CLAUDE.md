# CLAUDE.md — orientações para qualquer sessão do Claude neste repositório

Projeto Final de Ciência de Dados (UFES, IDS-T2). Equipe: Débora Azevedo, Guilherme Moraes e Matheus Goldner.
Leia este arquivo inteiro antes de mexer em código. Mantenha-o atualizado quando a estrutura ou as regras mudarem.

## 1. O projeto

**Objetivo:** analisar como hábitos alimentares, histórico familiar, atividade física e demografia se relacionam com o nível de
IMC (índice de massa corporal) e treinar/comparar classificadores de nível de IMC (6 classes OMS e 3 classes clínicas).

**Mudança de base (decisão da equipe):** o PDF da proposta usava o dataset UCI "Estimation of Obesity Levels" (2.111 registros,
77% sintéticos via SMOTE). Foi **trocado** pelo **NHANES (CDC/EUA)**, ciclos 2007–2018, ~32,6 mil adultos reais. O restante do plano
do PDF continua valendo, com uma exceção: a etapa "separar dados sintéticos dos reais" deixa de existir (NHANES é pesquisa real).

**Plano de modelagem (ainda NÃO implementado):** tratamento de dados; K-fold (estratificado); vários classificadores tradicionais;
um MLP para comparação; boxplots dos resultados por fold e testes estatísticos entre modelos (ex.: Friedman/Wilcoxon);
técnicas "modernas" fora do escopo da disciplina para comparar (ex.: gradient boosting, validação temporal por ciclo).

**Regra central anti-vazamento:** o rótulo é calculado do IMC = peso/altura². Portanto **`BMXBMI`, `BMXWT` e `BMXHT` nunca entram
em X**. Peso+altura servem só como modelo "teto" de referência (`Dataset.X_ceiling`) — o piso é um `DummyClassifier`.

## 2. Princípios de engenharia (obrigatórios)

1. **Tudo em módulos Python (`.py`), nunca em notebooks.** Notebooks (`.ipynb`) não são código do projeto. `Teste_Dados_2.ipynb`
   é o playground legado: serve de referência histórica, não deve ser estendido nem importado.
2. **Altamente modular e fácil de manter:** um módulo = uma responsabilidade; funções pequenas e puras quando possível
   (recebem DataFrame, devolvem DataFrame); sem estado global; sem caminhos escritos "na mão" (use `obesity.paths`).
3. **Spec declarativa como fonte única de verdade:** quais ciclos/módulos/variáveis usamos, tipo, grupo temático, papel e códigos
   especiais vivem em `src/obesity/data/spec.py`. Não replique listas de colunas em outros arquivos.
4. **Etapas idempotentes e reproduzíveis:** rodar de novo não deve quebrar nem duplicar nada; aleatoriedade sempre com `random_state`.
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
│   ├── models/                  preprocessing.py (ColumnTransformer por `spec.kind`) · random_forest.py (RF GPU/CPU + Dummy)
│   └── evaluation/              cv.py (K-fold estratificado + métricas) · experiments.py (RF vs baselines; grava reports/cv/)
├── tests/                       pytest
├── data/                        (gerado, fora do git)
│   ├── raw/nhanes/<ciclo>/      <MODULO>_<sufixo>.xpt e .htm — cópia fiel do CDC (~250 MB)
│   └── processed/               nhanes_adults.parquet, codebook.json, coverage.csv, build_log.json
└── reports/                     (gerado) data_overview.html + figures/{light,dark}/*.png + cv/*.csv (métricas por fold)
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
.venv/bin/obesity rf              # random forest vs Dummy, 3 classes, 5 folds (--target 6, --device gpu|cpu, --trees, --folds, --repeats)
.venv/bin/python -m pytest -q
```

Modelagem: `pip install -e ".[modeling]"`. Random forest em GPU NVIDIA: `pip install -e ".[modeling,gpu]"` (cuML/RAPIDS, `cuml-cu12`).
`--device auto` (padrão) usa a GPU se o cuML estiver instalado; `--device gpu` sem GPU dá erro (não cai em silêncio para a CPU).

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
- **GPU não acelera o treino da floresta aqui:** a matriz de treino tem ~13 MB (26 mil × 125), então a VRAM (32 GB na RTX 5090 da equipe) fica quase toda ociosa e
  a cuML perde para o `RandomForestClassifier` em CPU de 16 núcleos (~5,0 s vs ~2,4 s por fold, 500 árvores; mesmas métricas). A GPU só ganha na inferência (~2 ms vs ~130 ms).
  Quando a GPU compensar: florestas/boosting bem maiores, busca de hiperparâmetros, ou dados maiores. Meça antes de assumir.
- **cuML:** exige matriz densa (`build_preprocessor` já usa `sparse_threshold=0`); `output_type="numpy"` é necessário para os scorers do sklearn; `n_streams=1` treina ~2,4x
  mais devagar e, com `random_state` fixo, os resultados com `n_streams` 1..32 foram idênticos nos testes. O aviso do Treelite (4.7 vs 4.8) é inofensivo e é silenciado.

## 8. Estado atual e próximos passos

**Feito:** pipeline de dados completo e testado (download → base processada → codebook), relatório HTML de exploração, CLI, testes.
Modelagem iniciada: pré-processamento por `spec.kind` em `Pipeline`, baselines Dummy, random forest (GPU/CPU), K-fold estratificado (repetível) e métricas
(acurácia, acurácia balanceada, F1 macro, MCC, QWK) por fold em `reports/cv/`. **Primeiro resultado (RF, 3 classes, 5 folds):** acurácia 0,518 ± 0,007, acurácia balanceada
0,504, MCC 0,268, QWK 0,376, contra 0,384 / 0,333 / 0 / 0 do Dummy majoritário. Sem ajuste de hiperparâmetros (`min_samples_leaf=5`, 500 árvores).
**Próximo (nesta ordem sugerida):** (1) modelo-teto (peso+altura, `Dataset.X_ceiling`) e mais modelos tradicionais (regressão logística, kNN, árvore, SVM...);
(2) boxplots por fold e testes estatísticos (Friedman + pós-teste) sobre `reports/cv/`; (3) MLP; (4) ablação por grupo temático e validação temporal por ciclo;
(5) técnicas extras (gradient boosting etc.); (6) importância de variáveis (preferir permutação a impureza: os nutrientes são colineares).
