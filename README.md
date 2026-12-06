# Classificador de índice de massa corporal (NHANES)

Projeto Final de Ciência de Dados · UFES · Débora Azevedo, Guilherme Moraes e Matheus Goldner

Relaciona hábitos alimentares, histórico familiar, atividade física e demografia ao nível de IMC de adultos, usando o
**NHANES** (CDC/EUA, ciclos 2007–2018) em vez do dataset UCI da proposta original. **Peso e altura nunca entram no modelo
principal** (o rótulo é calculado a partir deles); servem só como referência de "teto".

> Orientações de arquitetura e convenções (para pessoas e para o Claude): veja [CLAUDE.md](CLAUDE.md).

## Começando

```bash
uv venv .venv && uv pip install -e ".[dev]"     # ou: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/obesity all                            # baixa ~250 MB do CDC, monta a base e gera o relatório (menos de 1 min)
```

Para os modelos: `pip install -e ".[modeling]"` (scikit-learn, seaborn). Com GPU NVIDIA, `pip install -e ".[modeling,gpu]"` instala o cuML (o SVM roda na GPU). Rede neural: PyTorch, instalado com `uv pip install torch --index-url https://download.pytorch.org/whl/cu129` (mantém o CUDA 12 do cuML).

Depois abra **`reports/data_overview.html`** no navegador: é a "cara dos dados" (amostra de participantes decodificada,
catálogo de variáveis, distribuições, relação com o IMC, valores ausentes e checagens de qualidade).
O relatório abre no **tema escuro**; o botão no canto superior direito alterna para o claro (a escolha fica salva no navegador).

| Comando | O que faz |
|---|---|
| `obesity download` | baixa os `.xpt` (dados) e `.htm` (documentação) do CDC para `data/raw/` |
| `obesity build` | junta os módulos, limpa, cria features e alvos → `data/processed/nhanes_adults.parquet` |
| `obesity report` | gera `reports/data_overview.html` e `reports/figures/*.png` |
| `obesity explain DBQ700` | mostra o que a variável significa e seus códigos oficiais |
| `obesity split` | sorteia, **uma única vez e sem seed**, teste (30%) + 5 folds no treino (70%) → `data/splits/split.csv` |
| `obesity cv --target 6_extremes` | as mesmas etapas com outra tarefa: `3` (padrão), `6_extremes`, `6_four` ou `6` (6 classes OMS); cada uma é uma bateria |
| `obesity cv` | treina cada configuração de cada modelo (`models/grids.py`) nos 5 folds → `data/experiments/<conjunto>/cv/` (pula as já feitas) |
| `obesity test` | **uma única vez, no fim**: melhor configuração de cada modelo (F1 macro médio), treino nos 70%, avaliação nos 30% → `data/experiments/<conjunto>/test/` (recusa com a grade incompleta ou se já tiver rodado) |
| `obesity analyze` | boxplots (seaborn) + Friedman/Wilcoxon; no teste: F1, matrizes de confusão e McNemar → `reports/experiments/<conjunto>/` |
| `obesity shap` | SHAP dos modelos finais (já avaliados no teste) em 1.000 pessoas do teste: importância de cada variável por classe → `reports/experiments/<conjunto>/figures/shap_<modelo>.png` e `shap_imc_<modelo>.png` (direção do IMC) |
| `obesity shap-plots` | só redesenha os gráficos de SHAP na direção do IMC a partir dos valores gravados |
| `python -m pytest -q` | roda os testes |

`cv`, `test`, `shap` e `analyze` aceitam `--features full|controllable` (padrão `full`): cada conjunto de variáveis (`spec.FEATURE_SETS`) é uma
bateria separada, com a mesma divisão e a mesma grade. `controllable` usa só hábitos que a pessoa controla (alimentação, atividade física,
sono, tabaco e álcool).

## Usando os dados em código

```python
from obesity.data.dataset import load_dataset

ds = load_dataset()
ds.X          # features indicadoras (sem IMC/peso/altura)
ds.y6, ds.y3  # alvos ordenados: 6 classes OMS / 3 classes clínicas
ds.X_ceiling  # peso e altura — só para o modelo-teto de referência
ds.meta       # SEQN, CYCLE, BMXBMI
```

## De onde vêm os dados

13 módulos do NHANES × 6 ciclos de 2 anos = 78 arquivos, unidos pela chave `SEQN`
(demografia, medidas corporais, dieta, recordatório de 24h, atividade física, sono, depressão, condições médicas,
pressão/colesterol, diabetes, tabagismo, álcool, seguro de saúde). A lista completa, com tipo e grupo temático de cada variável,
está em [`src/obesity/data/spec.py`](src/obesity/data/spec.py).
