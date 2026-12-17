"""CLI determinista de selección de features (solo sobre train, sin data leakage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _ensure_src_on_path() -> None:
    """Permite importar spam_selector tanto si está instalado como desde el repo."""
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        candidate = parent / "src"
        if (candidate / "spam_selector").is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return


_ensure_src_on_path()

from spam_selector.selection import run_deterministic_selection  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Feature Selection determinista (train-only) para SMS Spam"
    )
    parser.add_argument(
        "--input", required=True, help="Ruta al archivo .zip o carpeta con JSONs"
    )
    parser.add_argument(
        "--top-k", type=int, default=40, help="Cantidad de n-gramas Chi2 a devolver"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.4,
        help="Proporción del dataset reservada para test (nunca usada en selección)",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=20,
        help="Semilla del split estratificado train/test (debe coincidir con benchmark.py)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Semilla determinista para Mutual Information",
    )
    parser.add_argument(
        "--mi-threshold",
        type=float,
        default=0.01,
        help="Umbral mínimo de Mutual Information para features estructurales",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Ruta opcional para guardar la salida determinista en disco",
    )
    args = parser.parse_args()

    result = run_deterministic_selection(
        input_path=args.input,
        top_k=args.top_k,
        test_size=args.test_size,
        split_seed=args.split_seed,
        random_state=args.random_state,
        mi_threshold=args.mi_threshold,
    )

    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized + "\n", encoding="utf-8")

    print(serialized)


if __name__ == "__main__":
    main()
