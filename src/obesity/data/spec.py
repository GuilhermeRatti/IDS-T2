"""Especificação declarativa dos dados: QUAIS ciclos, módulos e variáveis do NHANES usamos.

Esta é a fonte única de verdade do pipeline. Para adicionar uma variável (ou módulo inteiro)
basta declará-la aqui: download, leitura, limpeza de códigos especiais e relatórios passam a
enxergá-la automaticamente. Nada de listas de colunas espalhadas por outros arquivos.

Glossário NHANES: cada "ciclo" (2 anos de coleta) publica vários "módulos" (arquivos .XPT, um por
questionário/exame). O sufixo do arquivo identifica o ciclo (DEMO_J = demografia de 2017-2018).
Todos os arquivos se juntam pela chave SEQN (id do participante, único entre ciclos).
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------------------------
# Ciclos
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cycle:
    label: str  # "2017-2018"
    pub_year: str  # ano usado na URL de publicação do CDC
    suffix: str  # sufixo do arquivo: DEMO_<suffix>.xpt


CYCLES: tuple[Cycle, ...] = (
    Cycle("2007-2008", "2007", "E"),
    Cycle("2009-2010", "2009", "F"),
    Cycle("2011-2012", "2011", "G"),
    Cycle("2013-2014", "2013", "H"),
    Cycle("2015-2016", "2015", "I"),
    Cycle("2017-2018", "2017", "J"),
)
# 2019-2020 foi interrompido pela COVID-19 (coleta incompleta) e 2021+ mudou de desenho amostral:
# ficam de fora de propósito.

CDC_BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{pub_year}/DataFiles/{file}.{ext}"

# ---------------------------------------------------------------------------------------------
# Variáveis
# ---------------------------------------------------------------------------------------------

# Papéis (role) das colunas:
#   id            chave do participante
#   feature       entra em X (indicadores comportamentais/demográficos/clínicos)
#   intermediate  insumo bruto de uma feature derivada; removido após a engenharia de atributos
#   filter        usada só para filtrar a população; removida depois
#   target_source IMC medido; gera os alvos (NUNCA entra em X)
#   ceiling       peso/altura; só para o modelo "teto" de referência (NUNCA entra em X)
ROLE_ID = "id"
ROLE_FEATURE = "feature"
ROLE_INTERMEDIATE = "intermediate"
ROLE_FILTER = "filter"
ROLE_TARGET_SOURCE = "target_source"
ROLE_CEILING = "ceiling"

# Tipos (kind): guiam a escolha do gráfico e, futuramente, o pré-processamento.
KIND_NUMERIC = "numeric"
KIND_BINARY = "binary"  # 1=Sim / 2=Não (ou 1/2 em geral)
KIND_ORDINAL = "ordinal"
KIND_CATEGORICAL = "categorical"

GROUP_LABELS: dict[str, str] = {
    "id": "Identificação",
    "demografia": "Demografia",
    "medidas": "Medidas corporais",
    "habitos_alimentares": "Hábitos alimentares (questionário)",
    "nutrientes_dia1": "Nutrientes (recordatório 24h, dia 1)",
    "atividade_fisica": "Atividade física e sedentarismo",
    "sono": "Sono",
    "saude_mental": "Saúde mental",
    "historico_familiar": "Histórico familiar",
    "condicoes_medicas": "Condições médicas diagnosticadas",
    "substancias": "Tabaco e álcool",
    "acesso_saude": "Acesso à saúde",
}


@dataclass(frozen=True)
class Variable:
    name: str
    module: str  # módulo NHANES de origem ("derived" para atributos calculados por nós)
    group: str  # chave de GROUP_LABELS
    kind: str
    role: str = ROLE_FEATURE
    # Códigos especiais da documentação do CDC que significam "sem resposta" (Refused,
    # Don't know, top-codes que não são valores reais). Viram NaN em clean.apply_missing_codes.
    # O `obesity build` confere estes códigos contra o codebook oficial (codebook.audit_missing_codes).
    missing_codes: tuple[float, ...] = ()
    description: str = ""  # só para derivadas (as do CDC são descritas pelo codebook)


def _v(name, module, group, kind, role=ROLE_FEATURE, codes=(), description=""):
    return Variable(name, module, group, kind, role, tuple(codes), description)


_YN = (7, 9)  # Refused / Don't know em perguntas sim/não e categóricas curtas
_DAYS = (77, 99)  # idem para "número de dias"
_MINS = (7777, 9999)  # idem para "minutos"

VARIABLES: tuple[Variable, ...] = (
    # --- DEMO: demografia ------------------------------------------------------------------
    _v("SEQN", "DEMO", "id", KIND_NUMERIC, ROLE_ID),
    _v("RIAGENDR", "DEMO", "demografia", KIND_BINARY),  # 1=Masculino 2=Feminino
    _v("RIDAGEYR", "DEMO", "demografia", KIND_NUMERIC),  # idade; 80 = "80 ou mais" (top-code)
    _v("RIDRETH1", "DEMO", "demografia", KIND_CATEGORICAL),
    _v("DMDEDUC2", "DEMO", "demografia", KIND_ORDINAL, codes=_YN),
    _v("DMDMARTL", "DEMO", "demografia", KIND_CATEGORICAL, codes=_DAYS),
    _v("INDFMPIR", "DEMO", "demografia", KIND_NUMERIC),  # razão renda/pobreza; 5 = "5 ou mais"
    _v("RIDEXPRG", "DEMO", "demografia", KIND_CATEGORICAL, ROLE_FILTER),  # gestante no exame
    # --- BMX: exame físico -----------------------------------------------------------------
    _v("BMXBMI", "BMX", "medidas", KIND_NUMERIC, ROLE_TARGET_SOURCE),
    _v("BMXWT", "BMX", "medidas", KIND_NUMERIC, ROLE_CEILING),
    _v("BMXHT", "BMX", "medidas", KIND_NUMERIC, ROLE_CEILING),
    # --- DBQ: questionário de dieta e comportamento ----------------------------------------
    _v("DBQ700", "DBQ", "habitos_alimentares", KIND_ORDINAL, codes=_YN),  # quão saudável é a dieta
    _v("DBD895", "DBQ", "habitos_alimentares", KIND_NUMERIC, codes=(5555, 7777, 9999)),  # refeições fora de casa/sem
    _v("DBD900", "DBQ", "habitos_alimentares", KIND_NUMERIC, codes=(5555, 7777, 9999)),  # refeições de fast-food
    _v("DBD905", "DBQ", "habitos_alimentares", KIND_NUMERIC, codes=(6666, 7777, 9999)),  # comida pronta (30d)
    _v("DBD910", "DBQ", "habitos_alimentares", KIND_NUMERIC, codes=(6666, 7777, 9999)),  # congelados (30d)
    _v("DBQ197", "DBQ", "habitos_alimentares", KIND_CATEGORICAL, codes=_YN),  # consumo de laticínios
    # --- DR1TOT: recordatório alimentar de 24h (dia 1) -------------------------------------
    _v("DR1DRSTZ", "DR1TOT", "nutrientes_dia1", KIND_CATEGORICAL),  # status/qualidade do recordatório
    _v("DR1TKCAL", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TPROT", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TCARB", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TSUGR", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TFIBE", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TTFAT", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TSFAT", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TMFAT", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TPFAT", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TCHOL", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TSODI", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TCAFF", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1TALCO", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),
    _v("DR1_320Z", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),  # água total (g)
    _v("DR1TNUMF", "DR1TOT", "nutrientes_dia1", KIND_NUMERIC),  # nº de alimentos consumidos
    # --- PAQ: atividade física -------------------------------------------------------------
    # Pergunta-filtro (1=Sim/2=Não) -> dias/semana -> minutos/dia. Viram MIN_*_WK em features.py.
    _v("PAQ605", "PAQ", "atividade_fisica", KIND_BINARY, codes=_YN),  # trabalho vigoroso?
    _v("PAQ610", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _DAYS),
    _v("PAD615", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _MINS),
    _v("PAQ620", "PAQ", "atividade_fisica", KIND_BINARY, codes=_YN),  # trabalho moderado?
    _v("PAQ625", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _DAYS),
    _v("PAD630", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _MINS),
    _v("PAQ635", "PAQ", "atividade_fisica", KIND_BINARY, codes=_YN),  # caminha/pedala p/ se deslocar?
    _v("PAQ640", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _DAYS),
    _v("PAD645", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _MINS),
    _v("PAQ650", "PAQ", "atividade_fisica", KIND_BINARY, codes=_YN),  # lazer vigoroso?
    _v("PAQ655", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _DAYS),
    _v("PAD660", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _MINS),
    _v("PAQ665", "PAQ", "atividade_fisica", KIND_BINARY, codes=_YN),  # lazer moderado?
    _v("PAQ670", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _DAYS),
    _v("PAD675", "PAQ", "atividade_fisica", KIND_NUMERIC, ROLE_INTERMEDIATE, _MINS),
    _v("PAD680", "PAQ", "atividade_fisica", KIND_NUMERIC, codes=_MINS),  # minutos sentado/dia
    # --- SLQ: sono (a variável mudou de nome em 2015: SLD010H -> SLD012) -------------------
    _v("SLD010H", "SLQ", "sono", KIND_NUMERIC, ROLE_INTERMEDIATE, _DAYS),
    _v("SLD012", "SLQ", "sono", KIND_NUMERIC, ROLE_INTERMEDIATE),  # horas decimais, sem códigos especiais
    # --- DPQ: PHQ-9 (depressão) ------------------------------------------------------------
    _v("DPQ010", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ020", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ030", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ040", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ050", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_FEATURE, _YN),  # pouco apetite / comer demais
    _v("DPQ060", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ070", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ080", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    _v("DPQ090", "DPQ", "saude_mental", KIND_ORDINAL, ROLE_INTERMEDIATE, _YN),
    # --- Histórico familiar e condições médicas --------------------------------------------
    _v("MCQ300A", "MCQ", "historico_familiar", KIND_BINARY, codes=_YN),  # parente com infarto
    _v("MCQ300C", "MCQ", "historico_familiar", KIND_BINARY, codes=_YN),  # parente com diabetes
    _v("MCQ010", "MCQ", "condicoes_medicas", KIND_BINARY, codes=_YN),  # asma
    _v("BPQ020", "BPQ", "condicoes_medicas", KIND_BINARY, codes=_YN),  # hipertensão
    _v("BPQ080", "BPQ", "condicoes_medicas", KIND_BINARY, codes=_YN),  # colesterol alto
    _v("DIQ010", "DIQ", "condicoes_medicas", KIND_CATEGORICAL, codes=_YN),  # diabetes (3=limítrofe)
    # --- Tabaco, álcool, acesso à saúde ----------------------------------------------------
    _v("SMQ020", "SMQ", "substancias", KIND_BINARY, codes=_YN),  # fumou 100+ cigarros na vida?
    _v("SMQ040", "SMQ", "substancias", KIND_CATEGORICAL, codes=_YN),  # fuma atualmente? (só p/ quem fumou)
    _v("ALQ130", "ALQ", "substancias", KIND_NUMERIC, codes=(777, 999)),  # doses/dia (só p/ quem bebe)
    _v("HIQ011", "HIQ", "acesso_saude", KIND_BINARY, codes=_YN),  # tem plano de saúde?
)

# Atributos derivados (calculados em features.py). Não existem nos arquivos do CDC.
DERIVED: tuple[Variable, ...] = (
    _v("SLEEP_HRS", "derived", "sono", KIND_NUMERIC, description="Horas de sono em dia útil (SLD012; SLD010H nos ciclos antigos)"),
    _v("MIN_WORK_WK", "derived", "atividade_fisica", KIND_NUMERIC, description="Min/semana de atividade física no trabalho (vigorosa + moderada)"),
    _v("MIN_TRANS_WK", "derived", "atividade_fisica", KIND_NUMERIC, description="Min/semana caminhando ou pedalando para se deslocar"),
    _v("MIN_LEISURE_WK", "derived", "atividade_fisica", KIND_NUMERIC, description="Min/semana de atividade física no lazer (vigorosa + moderada)"),
    _v("PCT_CARB", "derived", "nutrientes_dia1", KIND_NUMERIC, description="Fração das kcal vinda de carboidratos (4 kcal/g)"),
    _v("PCT_PROT", "derived", "nutrientes_dia1", KIND_NUMERIC, description="Fração das kcal vinda de proteínas (4 kcal/g)"),
    _v("PCT_FAT", "derived", "nutrientes_dia1", KIND_NUMERIC, description="Fração das kcal vinda de gorduras (9 kcal/g)"),
    _v("PCT_SUGR", "derived", "nutrientes_dia1", KIND_NUMERIC, description="Fração das kcal vinda de açúcares (4 kcal/g)"),
    _v("FIBER_DENSITY", "derived", "nutrientes_dia1", KIND_NUMERIC, description="Gramas de fibra por 1000 kcal"),
    _v("PHQ9_SCORE", "derived", "saude_mental", KIND_NUMERIC, description="Escore PHQ-9 de depressão (0-27; exige >= 7 itens respondidos)"),
)

MODULE_LABELS: dict[str, str] = {
    "DEMO": "Demografia",
    "BMX": "Medidas corporais (exame físico)",
    "DBQ": "Dieta e comportamento alimentar (questionário)",
    "DR1TOT": "Recordatório alimentar de 24h, dia 1 (totais de nutrientes)",
    "PAQ": "Atividade física",
    "SLQ": "Sono",
    "DPQ": "Depressão (PHQ-9)",
    "MCQ": "Condições médicas e histórico familiar",
    "BPQ": "Pressão arterial e colesterol (questionário)",
    "DIQ": "Diabetes",
    "SMQ": "Tabagismo",
    "ALQ": "Álcool",
    "HIQ": "Seguro de saúde",
}

# ---------------------------------------------------------------------------------------------
# Consultas sobre a spec
# ---------------------------------------------------------------------------------------------

_BY_NAME: dict[str, Variable] = {v.name: v for v in (*VARIABLES, *DERIVED)}


def get_variable(name: str) -> Variable | None:
    return _BY_NAME.get(name)


def module_names() -> list[str]:
    """Módulos NHANES na ordem de declaração (DEMO primeiro: é a base do merge)."""
    return list(dict.fromkeys(v.module for v in VARIABLES))


def columns_for(module: str) -> list[str]:
    cols = [v.name for v in VARIABLES if v.module == module]
    return cols if "SEQN" in cols else ["SEQN", *cols]


def names_with_role(role: str, *, derived: bool = True) -> list[str]:
    pool = (*VARIABLES, *DERIVED) if derived else VARIABLES
    return [v.name for v in pool if v.role == role]


def feature_names() -> list[str]:
    """Colunas de X na ordem final do dataset: features cruas (ordem da spec) + derivadas."""
    return names_with_role(ROLE_FEATURE)


# ---------------------------------------------------------------------------------------------
# Conjuntos de variáveis (uma bateria de experimentos por conjunto)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSet:
    name: str
    label: str  # para gráficos e relatórios
    description: str
    groups: tuple[str, ...] | None = None  # grupos temáticos incluídos (None = todos)
    exclude: tuple[str, ...] = ()  # variáveis fora mesmo estando num grupo incluído


FEATURE_SETS: dict[str, FeatureSet] = {
    fs.name: fs
    for fs in (
        FeatureSet("full", "Todas as variáveis", "Todas as features da spec (demografia, hábitos, clínicas...)"),
        # Só o que a pessoa pode mudar por conta própria: o que come, quanto se mexe, quanto dorme, se fuma/bebe.
        # Fora: demografia (sexo, idade, raça, escolaridade, estado civil, renda), histórico familiar, condições
        # médicas (diagnósticos; também causalidade reversa), saúde mental (PHQ-9 e DPQ050 são sintomas, não escolhas)
        # e plano de saúde. DR1DRSTZ sai porque é o status/qualidade do recordatório, não um hábito.
        FeatureSet(
            "controllable",
            "Variáveis controláveis",
            "Só hábitos modificáveis: alimentação (questionário e recordatório 24h), atividade física, sono, tabaco e álcool",
            groups=("habitos_alimentares", "nutrientes_dia1", "atividade_fisica", "sono", "substancias"),
            exclude=("DR1DRSTZ",),
        ),
    )
}
DEFAULT_FEATURE_SET = "full"


def feature_set_names(name: str) -> list[str]:
    """Colunas de X de um conjunto, na ordem de `feature_names()`."""
    if name not in FEATURE_SETS:
        raise KeyError(f"Conjunto de variáveis desconhecido: {name} (opções: {', '.join(FEATURE_SETS)})")
    fs = FEATURE_SETS[name]
    return [n for n in feature_names() if (fs.groups is None or _BY_NAME[n].group in fs.groups) and n not in fs.exclude]


def file_stem(module: str, cycle: Cycle) -> str:
    return f"{module}_{cycle.suffix}"
