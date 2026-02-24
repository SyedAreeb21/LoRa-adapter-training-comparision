import os
import random
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

import evaluate
from peft import LoraConfig, get_peft_model

@dataclass
class Config:
    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "glue"
    dataset_config: str = "sst2"
    num_train_samples: int = 1000
    num_val_samples: int = 500
    batch_size: int = 32
    num_epochs: int = 5
    lr: float = 3e-4
    seed: int = 42
    output_dir: str = "./out_lora_adapter"

cfg = Config()

random.seed(cfg.seed)
np.random.seed(cfg.seed)
torch.manual_seed(cfg.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(cfg.seed)

raw_datasets = load_dataset(cfg.dataset_name, cfg.dataset_config)
tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)

def preprocess_function(examples):
    return tokenizer(examples["sentence"], truncation=True)

tokenized_datasets = raw_datasets.map(
    preprocess_function,
    batched=True,
    remove_columns=["sentence", "idx"]
)

train_dataset = tokenized_datasets["train"].shuffle(seed=cfg.seed).select(range(cfg.num_train_samples))
eval_dataset = tokenized_datasets["validation"].shuffle(seed=cfg.seed).select(range(cfg.num_val_samples))

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)
    return {"accuracy": acc["accuracy"]}

def get_base_model_and_tokenizer():
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2)
    return model

def freeze_model_params(model):
    for param in model.parameters():
        param.requires_grad = False

def train_with_lora():
    model = get_base_model_and_tokenizer()

    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_lin", "k_lin", "v_lin"],
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS"
    )

    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[LoRA] Trainable params: {trainable_params} / {total_params} ({100*trainable_params/total_params:.2f}%)")

    training_args = TrainingArguments(
        output_dir=os.path.join(cfg.output_dir, "lora"),
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.num_epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        remove_unused_columns=False,
        seed=cfg.seed,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    eval_res = trainer.evaluate(eval_dataset=eval_dataset)
    print(f"[LoRA] Eval results: {eval_res}")
    return trainer, eval_res

class AdapterHead(nn.Module):
    def __init__(self, hidden_size: int, adapter_size: int = 64):
        super().__init__()
        self.down_proj = nn.Linear(hidden_size, adapter_size)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(adapter_size, hidden_size)

    def forward(self, x):
        z = self.down_proj(x)
        z = self.activation(z)
        z = self.up_proj(z)
        return z

class ModelWithAdapter(nn.Module):
    def __init__(self, base_model_name: str, adapter_size: int = 64, num_labels: int = 2):
        super().__init__()
        self.backbone = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=num_labels)
        freeze_model_params(self.backbone)
        hidden_size = self.backbone.config.hidden_size
        self.adapter = AdapterHead(hidden_size, adapter_size)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        outputs = self.backbone.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts
        adapter_out = self.adapter(pooled)
        combined = pooled + adapter_out
        logits = self.classifier(combined)
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            return {"loss": loss, "logits": logits}
        return {"logits": logits}

def train_with_adapter():
    adapter_model = ModelWithAdapter(cfg.model_name, adapter_size=64, num_labels=2)

    trainable_params = sum(p.numel() for p in adapter_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in adapter_model.parameters())
    print(f"[Adapter] Trainable params: {trainable_params} / {total_params} ({100*trainable_params/total_params:.2f}%)")

    class HFAdapterModule(nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids=None, attention_mask=None, labels=None):
            out = self.wrapped(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            return out

    wrapped_model = HFAdapterModule(adapter_model)

    def compute_metrics_adapter(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_metric.compute(predictions=preds, references=labels)
        return {"accuracy": acc["accuracy"]}

    training_args = TrainingArguments(
        output_dir=os.path.join(cfg.output_dir, "adapter"),
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.num_epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        remove_unused_columns=False,
        seed=cfg.seed,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to="none"
    )

    trainer = Trainer(
        model=wrapped_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics_adapter
    )

    trainer.train()
    eval_res = trainer.evaluate(eval_dataset=eval_dataset)
    print(f"[Adapter] Eval results: {eval_res}")
    return trainer, eval_res

def main():
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("== Starting LoRA training ==")
    lora_trainer, lora_res = train_with_lora()

    print("\n== Starting Adapter training ==")
    adapter_trainer, adapter_res = train_with_adapter()

    print("\n=== Comparison Summary ===")
    print(f"LoRA eval accuracy: {lora_res.get('eval_accuracy', lora_res.get('accuracy', 'N/A'))}")
    print(f"Adapter eval accuracy: {adapter_res.get('eval_accuracy', adapter_res.get('accuracy', 'N/A'))}")

if __name__ == "__main__":
    main()
