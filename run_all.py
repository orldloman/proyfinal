from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_pipeline import create_corpus, fetch_all, load_config
from src.experiment import run_final_test, run_validation
from src.reporting import make_figures
from src.paper_results import generate_latex_results

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el pipeline reproducible del proyecto P13.")
    parser.add_argument("--stage", choices=["all", "fetch", "prepare", "validation", "test", "figures"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.stage in ("all", "fetch"):
        manifest = fetch_all(config, ROOT)
        print("MANIFIESTO DE DATOS")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        if args.stage == "fetch":
            return
    elif args.stage == "prepare":
        manifest = create_corpus(config, ROOT / "data/raw/openalex_raw.csv", ROOT / "data/raw/arxiv_raw.csv", ROOT / "data/processed")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if args.stage in ("all", "validation"):
        result = run_validation(config, ROOT)
        print("VALIDACIÓN")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.stage == "validation":
            return

    if args.stage in ("all", "test"):
        result = run_final_test(config, ROOT)
        print("EVALUACIÓN FINAL")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.stage == "test":
            return

    if args.stage in ("all", "figures"):
        generated = make_figures(ROOT)
        paper_results = generate_latex_results(ROOT)
        print("FIGURAS")
        print(json.dumps(generated, ensure_ascii=False, indent=2))
        print(f"Resultados LNCS sincronizados: {paper_results.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
