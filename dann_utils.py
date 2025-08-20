from __future__ import annotations
import os
import math
import random
import json
from dataclasses import dataclass
from datasets import load_dataset, ClassLabel
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler

from transformers import (
    AutoTokenizer,
    AutoModel,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed,
)
from transformers.trainer_callback import TrainerCallback
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

@dataclass
class Config:
    data_dir: str = "processed"
    reddit_file: str = "reddit_binary.csv"
    youtube_file: str = "youtube_binary.csv"
    twitter_gab_file: str = "twitter_gab_binary.csv"

    base_model: str = "checkpoints/roberta_base_biasly"
    fallback_model: str = "roberta-base"

    out_dir: str = "checkpoints/dann_roberta"

    seed: int = 42
    max_length: int = 256
    num_domains: int = 3

    # trainer
    batch_size: int = 24
    eval_batch_size: int = 64
    epochs: int = 3
    lr_encoder: float = 2e-5
    lr_heads: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    fp16: bool = True

    # dann
    lambda_max: float = 0.2
    lambda_gamma: float = 10.0

DOMAIN_MAP = {"reddit": 0, "youtube": 1, "twitter_gab": 2}

def load_domain_df(path: str, domain_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"csv at {path} must contain 'text' and 'label' columns")
    df = df[["text", "label"]].copy()
    df["label"] = df["label"]
    df["domain"] = domain_name
    df["domain_id"] = DOMAIN_MAP[domain_name]
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    return df
    

def _split_domain_with_hf(csv_path: str, domain_name: str, test_frac: float, val_total_frac: float, seed: int):
    ds = load_dataset("csv", data_files=csv_path)["train"]
    ds = ds.cast_column("label", ClassLabel(num_classes=2, names=["non_miso", "miso"]))

    split1 = ds.train_test_split(test_size=test_frac, stratify_by_column="label", seed=seed)
    train_all, test = split1["train"], split1["test"]

    remaining_frac = 1.0 - test_frac
    val_frac_remaining = val_total_frac / remaining_frac
    split2 = train_all.train_test_split(test_size=val_frac_remaining, stratify_by_column="label", seed=seed)
    train, val = split2["train"], split2["test"]

    def _to_df(hf_ds, dom):
        df = hf_ds.to_pandas()[["text", "label"]].dropna().reset_index(drop=True)
        df["label"] = df["label"].astype(int)
        df["domain"] = dom
        df["domain_id"] = DOMAIN_MAP[dom]
        return df

    return _to_df(train, domain_name), _to_df(val, domain_name), _to_df(test, domain_name)


class TextDomainDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        enc = self.tokenizer(
            row["text"], truncation=True, max_length=self.max_length, padding=False
        )
        item = {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(int(row["label"]), dtype=torch.long),
            "domain_id": torch.tensor(int(row["domain_id"]), dtype=torch.long)
        }
        return item

class DomainBalancedBatchSampler(Sampler[List[int]]):
    def __init__(self, dataset: TextDomainDataset, batch_size: int, num_domains: int = 3, seed: int = 42):
        assert batch_size % num_domains == 0
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_domains = num_domains
        self.per_domain = batch_size // num_domains
        self.rng = random.Random(seed)

        self.domain_to_indices: Dict[int, List[int]] = {d: [] for d in range(num_domains)}
        df = dataset.df
        for i in range(len(df)):
            d = int(df.iloc[i]["domain_id"])
            self.domain_to_indices[d].append(i)
        for d, idxs in self.domain_to_indices.items():
            if len(idxs) == 0:
                raise ValueError(f"{d} domain has no samples")

        self.approx_batches = sum(len(v) for v in self.domain_to_indices.values()) // self.batch_size

    def __iter__(self) -> Iterable[List[int]]:
        domain_iters = {d: self._shuffled_cycle(idxs) for d, idxs in self.domain_to_indices.items()}
        for _ in range(self.approx_batches):
            batch = []
            for d in range(self.num_domains):
                for _ in range(self.per_domain):
                    batch.append(next(domain_iters[d]))
            self.rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.approx_batches

    def _shuffled_cycle(self, idxs: List[int]):
        while True:
            self.rng.shuffle(idxs)
            for i in idxs:
                yield i

class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None

def grad_reverse(x, lambd: float):
    return GradientReversalFn.apply(x, lambd)

class DANNRoberta(nn.Module):
    def __init__(self, base_model: str, fallback_model: str, num_labels: int = 2, num_domains: int = 3):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(base_model)
        except Exception as e:
            print(f"failed to load base model '{base_model}': {e}\nfalling back to '{fallback_model}'.")
            self.encoder = AutoModel.from_pretrained(fallback_model)

        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.task_head = nn.Linear(hidden, num_labels)
        self.domain_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_domains)
        )
        self.num_labels = num_labels
        self.num_domains = num_domains
        self.grl_lambda: float = 0.0

    def set_lambda(self, lambd: float):
        self.grl_lambda = float(lambd)

    def forward(self, input_ids=None, attention_mask=None, labels=None, domain_id=None, **kwargs):
        enc = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = enc.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)

        task_logits = self.task_head(pooled)
        feats_rev = grad_reverse(pooled, self.grl_lambda) if self.training else pooled
        domain_logits = self.domain_head(feats_rev)

        output = {"logits": task_logits, "domain_logits": domain_logits}
        loss_fct = None

        if labels is not None:
            if loss_fct is None:
                loss_fct = nn.CrossEntropyLoss()
            task_loss = loss_fct(task_logits, labels)
            output["task_loss"] = task_loss
            output["loss"] = task_loss

        if domain_id is not None:
            if loss_fct is None:
                loss_fct = nn.CrossEntropyLoss()
            domain_loss = loss_fct(domain_logits, domain_id)
            output["domain_loss"] = domain_loss

        return output

class DannLambdaScheduler(TrainerCallback):
    def __init__(self, lambda_max: float, gamma: float):
        self.lambda_max = lambda_max
        self.gamma = gamma

    def _lambda(self, progress: float) -> float:
        return self.lambda_max * (2.0 / (1.0 + math.exp(-self.gamma * progress)) - 1.0)

    def on_step_begin(self, args, state, control, **kwargs):
        if state.max_steps > 0:
            progress = min(1.0, state.global_step / state.max_steps)
            lambd = self._lambda(progress)
            model = kwargs.get("model", None)
            if model is not None and hasattr(model, "set_lambda"):
                model.set_lambda(lambd)
        return control

class NeverSaveCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = False
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = False
        return control

class DANNTrainer(Trainer):
    def __init__(self, *args, lambda_max: float = 0.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_max = lambda_max

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        task_loss = outputs.get("task_loss")
        domain_loss = outputs.get("domain_loss")
        if model.training:
            lambd = getattr(model, "grl_lambda", self.lambda_max)
            loss = task_loss + lambd * domain_loss
        else:
            loss = task_loss
        return (loss, outputs) if return_outputs else loss

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("training requires a train_dataset")
        batch_sampler = DomainBalancedBatchSampler(
            dataset=self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            num_domains=3,
            seed=self.args.seed
        )
        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory
        )


# metrics
def build_compute_metrics(averaging="macro"):
    def _compute(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple) and len(logits) > 0:
            logits = logits[0]
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average=averaging, zero_division=0)
        try:
            probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
            auroc = roc_auc_score(labels, probs)
        except Exception:
            auroc = float("nan")
        return {"accuracy": acc, "precision": p, "recall": r, "f1": f1, "auroc": auroc}
    return _compute

def prepare_data_hf(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reddit_path = os.path.join(cfg.data_dir, cfg.reddit_file)
    youtube_path = os.path.join(cfg.data_dir, cfg.youtube_file)
    tg_path = os.path.join(cfg.data_dir, cfg.twitter_gab_file)

    test_frac = 0.20
    val_total_frac = 0.10

    r_tr, r_val, r_te = _split_domain_with_hf(reddit_path, "reddit", test_frac, val_total_frac, cfg.seed)
    y_tr, y_val, y_te = _split_domain_with_hf(youtube_path, "youtube", test_frac, val_total_frac, cfg.seed)
    g_tr, g_val, g_te = _split_domain_with_hf(tg_path, "twitter_gab", test_frac, val_total_frac, cfg.seed)

    train_df = pd.concat([r_tr, y_tr, g_tr]).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    val_df   = pd.concat([r_val, y_val, g_val]).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    test_df  = pd.concat([r_te, y_te, g_te]).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    return train_df, val_df, test_df

def make_tokenizer(cfg: Config):
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(cfg.fallback_model, use_fast=True)
    return tokenizer

def make_datasets(train_df, val_df, test_df, tokenizer, max_length):
    train_ds = TextDomainDataset(train_df, tokenizer, max_length)
    val_ds = TextDomainDataset(val_df, tokenizer, max_length)
    test_ds = TextDomainDataset(test_df, tokenizer, max_length)
    return train_ds, val_ds, test_ds

def build_param_groups(model: nn.Module, cfg: Config):
    no_decay = ["bias", "LayerNorm.weight"]
    encoder_params, head_params = [], []
    for n, p in model.named_parameters():
        if n.startswith("task_head") or n.startswith("domain_head"):
            head_params.append((n, p))
        else:
            encoder_params.append((n, p))
    param_groups = [
        {
            "params": [p for n, p in encoder_params if not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.weight_decay,
            "lr": cfg.lr_encoder
        },
        {
            "params": [p for n, p in encoder_params if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "lr": cfg.lr_encoder
        },
        {
            "params": [p for n, p in head_params if not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.weight_decay,
            "lr": cfg.lr_heads
        },
        {
            "params": [p for n, p in head_params if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "lr": cfg.lr_heads
        }
    ]
    return param_groups

def bind_optimizer_with_param_groups(trainer: Trainer, param_groups):
    def create_optimizer_and_scheduler(num_training_steps: int):
        if trainer.optimizer is None:
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(trainer.args)
            trainer.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
        if trainer.lr_scheduler is None:
            trainer.create_scheduler(num_training_steps=num_training_steps)
    trainer.create_optimizer_and_scheduler = create_optimizer_and_scheduler

def train_dann(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)

    train_df, val_df, test_df = prepare_data_hf(cfg)

    split_dir = os.path.join(cfg.out_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)
    train_df.to_csv(os.path.join(split_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(split_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(split_dir, "test.csv"), index=False)

    tokenizer = make_tokenizer(cfg)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    train_ds, val_ds, test_ds = make_datasets(train_df, val_df, test_df, tokenizer, cfg.max_length)

    model = DANNRoberta(cfg.base_model, cfg.fallback_model, num_labels=2, num_domains=cfg.num_domains)

    args = TrainingArguments(
        output_dir=cfg.out_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        learning_rate=cfg.lr_encoder,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=50,
        gradient_accumulation_steps=1,
        fp16=cfg.fp16,
        max_grad_norm=cfg.grad_clip,
        seed=cfg.seed,
        dataloader_num_workers=4,
        save_steps=10**12,
        save_only_model=True
    )

    trainer = DANNTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics("macro"),
        optimizers=(None, None)
    )

    param_groups = build_param_groups(model, cfg)
    bind_optimizer_with_param_groups(trainer, param_groups)

    trainer.add_callback(DannLambdaScheduler(lambda_max=cfg.lambda_max, gamma=cfg.lambda_gamma))
    trainer.add_callback(NeverSaveCallback())

    trainer.train()

    final_dir = cfg.out_dir
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    eval_metrics = trainer.evaluate(eval_dataset=val_ds)
    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")

    with open(os.path.join(cfg.out_dir, "metrics.json"), "w") as f:
        json.dump({**eval_metrics, **test_metrics}, f, indent=2)

    return {
        "trainer": trainer,
        "eval_metrics": eval_metrics,
        "test_metrics": test_metrics,
        "paths": {
            "out_dir": cfg.out_dir,
            "splits_dir": os.path.join(cfg.out_dir, "splits"),
            "metrics_json": os.path.join(cfg.out_dir, "metrics.json")
        }
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=Config.data_dir)
    parser.add_argument("--reddit_file", type=str, default=Config.reddit_file)
    parser.add_argument("--youtube_file", type=str, default=Config.youtube_file)
    parser.add_argument("--twitter_gab_file", type=str, default=Config.twitter_gab_file)
    parser.add_argument("--base_model", type=str, default=Config.base_model)
    parser.add_argument("--fallback_model", type=str, default=Config.fallback_model)
    parser.add_argument("--out_dir", type=str, default=Config.out_dir)
    parser.add_argument("--batch_size", type=int, default=Config.batch_size)
    parser.add_argument("--eval_batch_size", type=int, default=Config.eval_batch_size)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--max_length", type=int, default=Config.max_length)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--lambda_max", type=float, default=Config.lambda_max)
    parser.add_argument("--lambda_gamma", type=float, default=Config.lambda_gamma)
    parser.add_argument("--lr_encoder", type=float, default=Config.lr_encoder)
    parser.add_argument("--lr_heads", type=float, default=Config.lr_heads)
    parser.add_argument("--weight_decay", type=float, default=Config.weight_decay)
    parser.add_argument("--warmup_ratio", type=float, default=Config.warmup_ratio)
    parser.add_argument("--grad_clip", type=float, default=Config.grad_clip)
    parser.add_argument("--fp16", action="store_true")

    args = parser.parse_args()
    cfg = Config(
        data_dir=args.data_dir,
        reddit_file=args.reddit_file,
        youtube_file=args.youtube_file,
        twitter_gab_file=args.twitter_gab_file,
        base_model=args.base_model,
        fallback_model=args.fallback_model,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        max_length=args.max_length,
        seed=args.seed,
        lambda_max=args.lambda_max,
        lambda_gamma=args.lambda_gamma,
        lr_encoder=args.lr_encoder,
        lr_heads=args.lr_heads,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_clip=args.grad_clip,
        fp16=args.fp16,
    )
    res = train_dann(cfg)
    print("validation metrics: ", res["eval_metrics"])
    print("test metrics: ",      res["test_metrics"])
