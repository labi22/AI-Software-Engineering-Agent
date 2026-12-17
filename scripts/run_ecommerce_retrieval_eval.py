"""Run the 25-query E-Commerce Intelligence Platform retrieval benchmark.

The runner intentionally reuses ``run_eval.py`` so score definitions and the
four retrieval configurations remain directly comparable with eval_results_groq1.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval and optional Groq generation on the E-Commerce Intelligence Platform."
    )
    parser.add_argument(
        "--repo",
        default=str(ROOT_DIR / "_eval_ecommerce"),
        help="Local clone of labi22/E-Commerce-Intelligence-Platform.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "eval_results_ecommerce.md"),
        help="Markdown report path.",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Run retrieval only (recommended while iterating on retrieval).",
    )
    parser.add_argument(
        "--max-gen-queries",
        type=int,
        default=5,
        help="Maximum Groq generation evaluations; defaults to five to preserve quota.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Local Hugging Face embedding model used for dense and hybrid retrieval.",
    )
    args = parser.parse_args()

    repo_path = Path(args.repo).resolve()
    if not repo_path.is_dir() or not (repo_path / "README.md").is_file():
        parser.error(
            f"Repository is unavailable at {repo_path}. Clone the target repository first, then rerun."
        )

    asyncio.run(
        run_evaluation(
            repo_path_str=str(repo_path),
            dataset_path_str=str(ROOT_DIR / "data" / "ecommerce_eval_questions.json"),
            output_path_str=args.output,
            eval_generation=not args.skip_generation,
            max_gen_queries=args.max_gen_queries,
            llm_provider="groq",
            llm_model="openai/gpt-oss-20b",
            embedding_provider="huggingface",
            embedding_model=args.embedding_model,
        )
    )


if __name__ == "__main__":
    main()
