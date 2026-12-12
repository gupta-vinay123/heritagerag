import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ASPECTS = [
    "crowd",
    "cleanliness_maintenance",
    "tickets_queue",
    "guides_scams",
    "accessibility",
    "photography",
    "value_for_money",
]
LABEL2ID = {"not_mentioned": 0, "positive": 1, "negative": 2, "neutral": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class ABSADataset(Dataset):
    def __init__(self, rows: List[dict], tokenizer, max_length: int = 192, has_labels: bool = True):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.has_labels = has_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        text = row.get("text_clean") or row.get("text_original") or row.get("text") or ""
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if self.has_labels:
            aspects = row.get("aspects") or {}
            labels = [LABEL2ID.get(aspects.get(a, "not_mentioned"), 0) for a in ASPECTS]
            item["labels"] = torch.tensor(labels, dtype=torch.long)
        return item


class MultiHeadABSA(nn.Module):
    def __init__(self, model_name: str, num_aspects: int = 7, num_classes: int = 4, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_aspects * num_classes)
        self.num_aspects = num_aspects
        self.num_classes = num_classes

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling over non-padding tokens
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        logits = self.head(self.dropout(pooled))
        return logits.view(-1, self.num_aspects, self.num_classes)


@torch.no_grad()
def evaluate(model: MultiHeadABSA, loader: DataLoader, device: str) -> Dict:
    model.eval()
    all_preds, all_true = [], []
    use_amp = device == "cuda"
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids, attention_mask)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_true.append(batch["labels"].numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_true, axis=0)

    per_aspect = {}
    f1s, kappas = [], []
    for i, asp in enumerate(ASPECTS):
        macro_f1 = float(f1_score(y_true[:, i], y_pred[:, i], average="macro", zero_division=0))
        kappa = float(cohen_kappa_score(y_true[:, i], y_pred[:, i]))
        if np.isnan(kappa):
            kappa = 0.0
        per_aspect[asp] = {"macro_f1": round(macro_f1, 4), "cohen_kappa": round(kappa, 4)}
        f1s.append(macro_f1)
        kappas.append(kappa)

    return {
        "overall_macro_f1": round(float(np.mean(f1s)), 4),
        "overall_cohen_kappa": round(float(np.mean(kappas)), 4),
        "n_eval": int(len(y_true)),
        "per_aspect": per_aspect,
    }


@torch.no_grad()
def predict_file(model_dir: Path, input_path: Path, output_path: Path, batch_size: int = 16, max_length: int = 192):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = MultiHeadABSA(meta["base_model"]).to(device)
    model.load_state_dict(torch.load(model_dir / "student_weights.pt", map_location=device))
    model.eval()

    rows = load_jsonl(input_path)
    ds = ABSADataset(rows, tokenizer, max_length=max_length, has_labels=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds_all = []
    use_amp = device == "cuda"
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids, attention_mask)
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())

    y_pred = np.concatenate(preds_all, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row, pred in zip(rows, y_pred):
            row["aspects"] = {asp: ID2LABEL[int(pred[i])] for i, asp in enumerate(ASPECTS)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[PREDICT] Enriched {len(rows)} reviews -> {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/interim/reviews_absa_silver.jsonl")
    parser.add_argument("--gold-file", default="data/annotations/absa_gold_200.jsonl")
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--output-dir", default="models/absa_student")
    parser.add_argument("--metrics-out", default="eval/results/absa_metrics.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--predict-in", default=None, help="Run inference on a JSONL file using saved model")
    parser.add_argument("--predict-out", default="data/interim/reviews_clean.jsonl")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)

    if args.predict_in:
        predict_file(out_dir, Path(args.predict_in), Path(args.predict_out), max_length=args.max_length)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ABSA] Device: {device} | Base model: {args.model}")

    silver_rows = [r for r in load_jsonl(Path(args.train_file)) if r.get("aspects")]
    if len(silver_rows) < 20:
        raise ValueError(f"Need at least 20 labeled reviews in {args.train_file}, found {len(silver_rows)}.")

    gold_path = Path(args.gold_file)
    if gold_path.exists():
        gold_rows = [r for r in load_jsonl(gold_path) if r.get("aspects")]
        gold_ids = {r.get("review_id") for r in gold_rows}
        train_rows = [r for r in silver_rows if r.get("review_id") not in gold_ids]
        val_rows = gold_rows
        eval_source = "human_gold"
    else:
        train_rows, val_rows = train_test_split(silver_rows, test_size=0.15, random_state=42)
        eval_source = "silver_holdout_15pct"

    print(f"[ABSA] Train: {len(train_rows)} | Eval ({eval_source}): {len(val_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_loader = DataLoader(ABSADataset(train_rows, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ABSADataset(val_rows, tokenizer, args.max_length), batch_size=args.batch_size * 2, shuffle=False)

    model = MultiHeadABSA(args.model).to(device)
    # Slightly down-weight class 0 (not_mentioned) so rare aspects aren't ignored
    class_weights = torch.tensor([0.5, 1.2, 1.3, 1.3], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_steps = (len(train_loader) // args.grad_accum + 1) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_f1 = -1.0
    best_metrics = None
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits.view(-1, 4), labels.view(-1)) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        metrics = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(
            f"Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | "
            f"macro_f1={metrics['overall_macro_f1']} | kappa={metrics['overall_cohen_kappa']}"
        )

        if metrics["overall_macro_f1"] > best_f1:
            best_f1 = metrics["overall_macro_f1"]
            best_metrics = metrics
            torch.save(model.state_dict(), out_dir / "student_weights.pt")
            tokenizer.save_pretrained(out_dir)
            (out_dir / "meta.json").write_text(
                json.dumps({"base_model": args.model, "aspects": ASPECTS, "eval_source": eval_source}, indent=2),
                encoding="utf-8",
            )

    best_metrics["base_model"] = args.model
    best_metrics["eval_source"] = eval_source
    best_metrics["n_train"] = len(train_rows)

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    print(f"[DONE] Best student saved -> {out_dir} | Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()