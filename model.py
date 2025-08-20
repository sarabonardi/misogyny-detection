import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

class CSVDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, text_col: str = "text", label_col: str = "label", max_length: int = 256):
        self.texts = df[text_col].astype(str).tolist()
        self.labels = df[label_col].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        enc["labels"] = self.labels[idx]
        return enc


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path} must have 'text' and 'label' columns.")
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return df


def build_model_and_tokenizer(model_name: str, num_labels: int = 2):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    return model, tokenizer


def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro"),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall": recall_score(labels, preds, average="macro", zero_division=0),
    }


def train_and_eval(
    model_name: str,
    train_csv: str,
    eval_csvs: List[str],
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    weight_decay: float,
    warmup_ratio: float,
    seed: int,
    grad_accum_steps: int,
    fp16: bool,
):
    os.makedirs(output_dir, exist_ok=True)

    model, tokenizer = build_model_and_tokenizer(model_name)

    if torch.cuda.is_available():
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    # training setup
    train_df = load_csv(train_csv)
    train_ds = CSVDataset(train_df, tokenizer, max_length=max_length)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    args = TrainingArguments(
        output_dir=output_dir,
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        load_best_model_at_end=False,
        report_to="none",
        seed=seed,
        dataloader_pin_memory=True,
        gradient_accumulation_steps=grad_accum_steps,
        fp16=fp16,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=None,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    # train and save model
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # dataset evaluation
    print("cross-dataset evaluation")
    for i, path in enumerate(eval_csvs):
        eval_df = load_csv(path)
        eval_ds = CSVDataset(eval_df, tokenizer, max_length=max_length)
        metrics = trainer.evaluate(eval_dataset=eval_ds, metric_key_prefix=f"eval_{i}")
        name = os.path.basename(path)
        summary = {k.replace(f"eval_{i}_", ""): v for k, v in metrics.items() if k.startswith(f"eval_{i}_")}
        print(f"\n>> {name}")
        for k in ["accuracy", "f1", "precision", "recall", "loss"]:
            if k in summary:
                print(f"{k:>9}: {summary[k]:.4f}")


def parse_args():
    p = argparse.ArgumentParser(description="train on biasly dataset")
    p.add_argument("--model", type=str, default="roberta-large")
    p.add_argument("--train_csv", type=str, required=True")
    p.add_argument("--eval_csvs", type=str, nargs="+", required=True)
    p.add_argument("--output_dir", type=str, default="checkpoints/roberta_run")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--fp16", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_eval(
        model_name=args.model,
        train_csv=args.train_csv,
        eval_csvs=args.eval_csvs,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        grad_accum_steps=args.grad_accum_steps,
        fp16=args.fp16,
    )
