"""Fine-tune XLM-R or mDeBERTa for heritage review ABSA."""

from __future__ import annotations

import argparse


def train(model_name: str, data_path: str, output_dir: str, epochs: int = 3) -> None:
    """Placeholder training entrypoint for XLM-RoBERTa / mDeBERTa-v3."""
    print(f"[ABSA Train] model={model_name}, data={data_path}, out={output_dir}, epochs={epochs}")
    raise NotImplementedError("Hook up HuggingFace Trainer with data/annotations/ + data/processed/.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--data", default="data/processed/absa_train.jsonl")
    parser.add_argument("--out", default="models/absa-mdeberta")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args.model, args.data, args.out, args.epochs)


if __name__ == "__main__":
    main()
