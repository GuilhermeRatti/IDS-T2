"""Interface de linha de comando:  obesity <comando>   (ou: python -m obesity <comando>)

    obesity download          baixa os .xpt/.htm do CDC para data/raw/ (pula o que já existe)
    obesity build             monta data/processed/nhanes_adults.parquet (+ codebook, log)
    obesity report            gera reports/data_overview.html (visão geral dos dados)
    obesity explain DBQ700    mostra rótulo, pergunta e códigos oficiais de uma variável
    obesity split             sorteia (UMA vez, sem seed) teste 30% + 5 folds no treino 70% -> data/splits/
    obesity cv                treina/avalia cada configuração de cada modelo nos 5 folds -> data/experiments/<conjunto>/cv/
    obesity test              melhor config de cada modelo: treina nos 70%, avalia nos 30% -> data/experiments/<conjunto>/test/
    obesity shap              SHAP dos modelos finais no teste: importância das variáveis -> reports/experiments/<conjunto>/
    obesity analyze           boxplots + Friedman/Wilcoxon; no teste, confusão + McNemar -> reports/experiments/<conjunto>/
                              (cv/test/shap/analyze: --features full|controllable escolhe a bateria; padrão full)
    obesity all               download + build + report
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from obesity.models import MODELS  # tupla simples: não importa o scikit-learn


def _download(args: argparse.Namespace) -> None:
    from obesity.data.download import download_all

    counts = download_all(force=args.force, workers=args.workers)
    print(f"Download: {counts['downloaded']} baixados, {counts['cached']} já em cache.")


def _build(args: argparse.Namespace) -> None:
    from obesity.data.build import build

    info = build(
        download_missing=not args.no_download,
        force_download=args.force,
        exclude_pregnant=not args.keep_pregnant,
    )
    print(f"\nDataset: {info['n_rows']:,} adultos x {info['n_columns']} colunas ({info['n_features']} features).")
    for step in info["funnel"]:
        print(f"  {step['n']:>7,}  {step['step']}" + (f"   (-{step['dropped']:,})" if "dropped" in step else ""))
    if info["codebook_audit_problems"]:
        print(f"\nATENÇÃO: {len(info['codebook_audit_problems'])} problema(s) na auditoria de códigos especiais (veja acima).")


def _report(args: argparse.Namespace) -> None:
    from obesity.viz.report import build_report

    path = build_report()
    print(f"Relatório: {path}")


def _explain(args: argparse.Namespace) -> None:
    from obesity.data import codebook
    from obesity.paths import CODEBOOK_PATH

    if not CODEBOOK_PATH.exists():
        sys.exit("Codebook não encontrado. Rode `obesity build` primeiro.")
    book = codebook.load_codebook()
    for name in args.variables:
        print(codebook.explain(name, book))


def _split(args: argparse.Namespace) -> None:
    from obesity.data.dataset import load_dataset
    from obesity.evaluation import split as splitting
    from obesity.paths import SPLIT_PATH

    if SPLIT_PATH.exists():
        sys.exit(f"{SPLIT_PATH} já existe: a divisão é sorteada uma única vez. Para refazê-la, apague o arquivo à mão "
                 "(e os resultados em data/experiments/, que deixam de valer).")
    ds = load_dataset()
    split = splitting.make_split(ds.meta["SEQN"])
    info = splitting.split_info(splitting.align(split, ds.meta["SEQN"]), ds.y3.reset_index(drop=True))
    path = splitting.save_split(split, info)
    print(f"Divisão {info['split_hash']} salva em {path}")
    print(f"  treino {info['n_train']:,} (folds: {info['n_per_fold']}) · teste {info['n_test']:,}")


def _cv(args: argparse.Namespace) -> None:
    from obesity.evaluation.experiments import load_experiment_data, run_cv_config
    from obesity.models.grids import GRIDS, config_id
    from obesity.paths import cv_runs_dir

    data = load_experiment_data(args.features)
    todo = [(m, p) for m in args.models for p in GRIDS[m]]
    print(f"Conjunto {args.features} ({data.X.shape[1]} variáveis) · divisão {data.split_hash}: {len(todo)} configurações × 5 folds")
    for i, (model, params) in enumerate(todo, 1):
        start = time.perf_counter()
        folds = run_cv_config(data, model, params, root=cv_runs_dir(args.features), device=args.device, force=args.force)
        tag = f"[{i}/{len(todo)}] {model} {config_id(params)}"
        if folds is None:
            print(f"{tag}: já existe")
        else:
            f1 = folds["f1_macro"]
            print(f"{tag}: F1 {f1.mean():.3f} ± {f1.std(ddof=1):.3f}  ({time.perf_counter() - start:.0f} s)", flush=True)


def _test(args: argparse.Namespace) -> None:
    import json

    from obesity.evaluation import experiments as ex
    from obesity.paths import cv_runs_dir, test_runs_dir

    data = ex.load_experiment_data(args.features)
    test_root = test_runs_dir(args.features)
    per_fold = ex.collect_cv_results(cv_runs_dir(args.features), split_hash=data.split_hash)
    blockers = ex.final_test_blockers(per_fold, test_root)
    if blockers:
        sys.exit(f"O teste NÃO foi usado (conjunto {args.features}):\n  - " + "\n  - ".join(blockers))
    best = ex.best_configs(per_fold)
    print(f"Avaliação ÚNICA no teste, conjunto {args.features} ({len(best)} modelos). Depois dela, "
          f"`obesity test --features {args.features}` passa a recusar.")
    for row in best.itertuples():
        selected_by = {"metric": "f1_macro", "cv_mean": row.f1_macro_mean, "cv_std": row.f1_macro_std}
        # sem force: se uma execução anterior caiu no meio, os modelos já avaliados não são refeitos
        record = ex.run_final(data, row.model, json.loads(row.params), root=test_root, device=args.device,
                              selected_by=selected_by)
        status = "já avaliado (execução anterior interrompida)" if record is None else (
            f"F1 no teste {record['f1_macro']:.3f} (validação {row.f1_macro_mean:.3f})")
        print(f"{row.model} {row.config_id}: {status}", flush=True)
    print(f"Registro: {ex.write_final_test_lock(best, data.split_hash, test_root, args.features)}")


def _shap(args: argparse.Namespace) -> None:
    import pandas as pd

    from obesity.data import codebook
    from obesity.evaluation import experiments as ex
    from obesity.evaluation import explain
    from obesity.paths import experiments_report_dir, shap_dir, test_runs_dir
    from obesity.viz.experiment_figures import save_shap_figures

    data = ex.load_experiment_data(args.features)
    test_root = test_runs_dir(args.features)
    finals = ex.collect_test_results(test_root, split_hash=data.split_hash)
    if finals.empty or not ex.final_test_lock_path(test_root).exists():
        sys.exit(f"Sem modelos finais no conjunto {args.features}: o SHAP explica os modelos de `obesity test`.")
    finals = finals[~finals["model"].isin(explain.SKIP_MODELS) & (finals["model"].isin(args.models) if args.models else True)]
    background = explain.sample_rows(data, "train", args.background)
    rows = explain.sample_rows(data, "test", args.rows)
    print(f"Conjunto {args.features}: SHAP de {len(finals)} modelos em {len(rows)} pessoas do teste (fundo: {len(background)} do treino)")
    tables = []
    for r in finals.itertuples():
        start = time.perf_counter()
        result = explain.explain_model(data, r.model, r.directory, rows, background, permutations=args.permutations)
        err = explain.additivity_error(result, data, r.directory, rows)
        info = {"config_id": r.config_id, "n_explained": len(rows), "n_background": len(background),
                "permutations": args.permutations, "background_seqn": data.seqn[background].tolist(), "additivity_error": err}
        explain.save_result(result, shap_dir(args.features), info)
        table = explain.importance(result)
        tables.append(table)
        top = table.drop_duplicates("feature").head(5)["feature"].tolist()
        print(f"{r.model}: {time.perf_counter() - start:.0f} s · aditividade {err:.1e} · top 5: {', '.join(top)}", flush=True)
    importance = pd.concat(tables, ignore_index=True)
    out = experiments_report_dir(args.features)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    importance.to_csv(out / "tables" / "shap_importance.csv", index=False, float_format="%.6g")
    book = codebook.load_codebook()
    labels = {name: codebook.label_for(name, book) for name in data.X.columns}
    figures = save_shap_figures(importance, labels, out / "figures")
    print(f"Valores: {shap_dir(args.features)} · tabela: {out / 'tables' / 'shap_importance.csv'} · {len(figures)} figuras")


def load_experiment_classes() -> list[str]:
    from obesity.data.dataset import load_dataset

    return [str(c) for c in load_dataset().y3.cat.categories]


def _analyze(args: argparse.Namespace) -> None:
    from obesity.evaluation import analysis
    from obesity.evaluation.experiments import collect_cv_results, collect_test_results
    from obesity.evaluation.split import load_split, split_hash
    from obesity.paths import cv_runs_dir, experiments_report_dir, test_runs_dir
    from obesity.viz.experiment_figures import save_experiment_figures, save_test_figures

    current = split_hash(load_split())
    per_fold = collect_cv_results(cv_runs_dir(args.features), split_hash=current)
    if per_fold.empty:
        sys.exit(f"Sem resultados de validação cruzada no conjunto {args.features}. Rode `obesity cv --features {args.features}` antes.")
    tables = analysis.cv_tables(per_fold)
    test_results = collect_test_results(test_runs_dir(args.features), split_hash=current)
    tables.update(analysis.test_tables(test_results))
    out = experiments_report_dir(args.features)
    analysis.save_tables(tables, out / "tables")
    figures = save_experiment_figures(per_fold, tables["cv_best_configs"], out / "figures")
    figures += save_test_figures(tables, load_experiment_classes(), out / "figures")
    print(f"Conjunto de variáveis: {args.features}\n")

    cols = ["model", "config_id", "f1_macro_mean", "f1_macro_std", "fit_seconds_mean"]
    print("Melhor configuração por modelo (F1 macro, média ± desvio nos folds):")
    print(tables["cv_best_configs"][cols].to_string(index=False, float_format="%.3f"))
    print("\nModelos (melhor config), Wilcoxon pareado nos folds (p mínimo possível com 5 folds: 0,0625):")
    print(tables["cv_models_wilcoxon"].to_string(index=False, float_format="%.4f"))
    if "test_results" in tables:
        print("\nTeste (resultado direto de cada modelo):")
        cols = ["model", "config_id", "f1_macro", "accuracy", "balanced_accuracy", "mcc", "qwk"]
        print(tables["test_results"][cols].to_string(index=False, float_format="%.3f"))
        print("\nTeste, McNemar exato par a par (acertos; only_a/only_b = pessoas que só a/só b acertou):")
        print(tables["test_mcnemar"].to_string(index=False, float_format="%.4f"))
    print(f"\nTabelas: {out / 'tables'}  ·  figuras: {len(figures)} em {figures[0].parent.parent}")


def _all(args: argparse.Namespace) -> None:
    _build(argparse.Namespace(no_download=False, force=args.force, keep_pregnant=False))
    _report(args)


def _add_features_arg(p: argparse.ArgumentParser) -> None:
    from obesity.data.spec import DEFAULT_FEATURE_SET, FEATURE_SETS

    p.add_argument("--features", choices=list(FEATURE_SETS), default=DEFAULT_FEATURE_SET,
                   help="conjunto de variáveis em X (cada um é uma bateria com pastas próprias; padrão: %(default)s)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="obesity", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true", help="logs detalhados")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="baixa os dados brutos do CDC")
    p.add_argument("--force", action="store_true", help="rebaixa mesmo que já exista")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=_download)

    p = sub.add_parser("build", help="monta o dataset processado")
    p.add_argument("--force", action="store_true", help="rebaixa os dados brutos antes")
    p.add_argument("--no-download", action="store_true", help="não tenta baixar nada (usa só o que está em data/raw)")
    p.add_argument("--keep-pregnant", action="store_true", help="não exclui gestantes (RIDEXPRG = 1)")
    p.set_defaults(func=_build)

    p = sub.add_parser("report", help="gera o relatório HTML de visão geral")
    p.set_defaults(func=_report)

    p = sub.add_parser("explain", help="explica variáveis do NHANES (codebook)")
    p.add_argument("variables", nargs="+", metavar="VAR")
    p.set_defaults(func=_explain)

    p = sub.add_parser("split", help="sorteia a divisão treino/teste + folds (uma única vez, sem seed)")
    p.set_defaults(func=_split)

    p = sub.add_parser("cv", help="validação cruzada de todas as configurações (pula as já feitas)")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), metavar="MODELO",
                   help=f"subconjunto de {', '.join(MODELS)} (padrão: todos)")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="auto: SVM na GPU se houver cuML; os demais na CPU")
    p.add_argument("--force", action="store_true", help="refaz mesmo o que já tem resultado")
    _add_features_arg(p)
    p.set_defaults(func=_cv)

    p = sub.add_parser("test", help="UMA vez, no fim: melhor config de cada modelo, treino nos 70%%, avaliação nos 30%%")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="auto: SVM na GPU se houver cuML; os demais na CPU")
    _add_features_arg(p)
    p.set_defaults(func=_test)

    p = sub.add_parser("shap", help="SHAP dos modelos finais (já avaliados no teste): importância das variáveis")
    p.add_argument("--rows", type=int, default=1000, help="pessoas do teste explicadas (sorteadas, sem seed)")
    p.add_argument("--background", type=int, default=100, help="pessoas do treino usadas como fundo (referência)")
    p.add_argument("--permutations", type=int, default=2, help="permutações por pessoa (cada uma custa 2·nº de variáveis + 1 avaliações)")
    p.add_argument("--models", nargs="+", choices=MODELS, metavar="MODELO", help="subconjunto dos modelos (padrão: todos menos o dummy)")
    _add_features_arg(p)
    p.set_defaults(func=_shap)

    p = sub.add_parser("analyze", help="boxplots e testes estatísticos dos experimentos")
    _add_features_arg(p)
    p.set_defaults(func=_analyze)

    p = sub.add_parser("all", help="download + build + report")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_all)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
