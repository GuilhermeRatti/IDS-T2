"""Interface de linha de comando:  obesity <comando>   (ou: python -m obesity <comando>)

    obesity download          baixa os .xpt/.htm do CDC para data/raw/ (pula o que já existe)
    obesity build             monta data/processed/nhanes_adults.parquet (+ codebook, log)
    obesity report            gera reports/data_overview.html (visão geral dos dados)
    obesity explain DBQ700    mostra rótulo, pergunta e códigos oficiais de uma variável
    obesity rf                random forest (GPU se houver) vs baselines; grava as métricas por fold em reports/cv/
    obesity all               download + build + report
"""

from __future__ import annotations

import argparse
import logging
import sys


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


def _rf(args: argparse.Namespace) -> None:
    from obesity.evaluation.experiments import format_summary, random_forest_vs_baselines, save_folds

    per_fold, summary = random_forest_vs_baselines(
        args.target,
        device=args.device,
        n_estimators=args.trees,
        n_splits=args.folds,
        n_repeats=args.repeats,
    )
    print(f"\nRandom forest, alvo de {args.target} classes ({args.folds} folds x {args.repeats} repetição(ões)), média ± desvio entre folds:\n")
    print(format_summary(summary))
    print(f"\nMétricas por fold: {save_folds(per_fold, args.target)}")


def _all(args: argparse.Namespace) -> None:
    _build(argparse.Namespace(no_download=False, force=args.force, keep_pregnant=False))
    _report(args)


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

    p = sub.add_parser("rf", help="random forest (GPU se houver) vs baselines, com K-fold estratificado")
    p.add_argument("--target", type=int, choices=(3, 6), default=3, help="nº de classes de IMC (padrão: 3)")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="auto = GPU se o cuML estiver instalado")
    p.add_argument("--trees", type=int, default=500)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=1)
    p.set_defaults(func=_rf)

    p = sub.add_parser("all", help="download + build + report")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_all)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
