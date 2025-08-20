from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import evaluate

BASE = "checkpoints/roberta_base_biasly"
NUM_LABELS = 2

tokenizer = AutoTokenizer.from_pretrained(BASE)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

def build_model_with_lora():
    base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=NUM_LABELS)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=["query", "key", "value", "dense"],
    )
    return get_peft_model(base, lora_cfg)

acc_metric = evaluate.load("accuracy")
f1_metric  = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {
        "accuracy": acc_metric.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

def train_lora_for_domain(dataset, domain_name, output_dir):

    encoded = dataset.map(tokenize, batched=True)
    keep = ["input_ids", "attention_mask", "label"]
    encoded = encoded.remove_columns([c for c in encoded["train"].column_names if c not in keep])
    encoded.set_format("torch")

    model = build_model_with_lora()

    args = TrainingArguments(
        output_dir=f"{output_dir}/{domain_name}",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=50,
        report_to=[],
        seed=42
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        compute_metrics=compute_metrics,
    )
    
    trainer.train()

    metrics = trainer.evaluate(encoded["validation"])

    # save only the adapter weights
    model.save_pretrained(f"{output_dir}/{domain_name}_biasly_adapter")

    return metrics
