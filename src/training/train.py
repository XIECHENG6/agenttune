"""
QLoRA fine-tuning script for agent reasoning.

Adapted from the single-turn function calling trainer to handle
multi-step ReAct trajectories with longer sequence lengths.

Usage:
    python -m src.training.train --model_id Qwen/Qwen2.5-3B-Instruct --train_samples 500
"""

import argparse
import torch
import random
import numpy as np
from datetime import datetime
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


LORA_TARGETS = {
    "qwen": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "phi": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
}


def get_lora_targets(model_id):
    model_lower = model_id.lower()
    if "phi" in model_lower:
        return LORA_TARGETS["phi"]
    elif "llama" in model_lower:
        return LORA_TARGETS["llama"]
    return LORA_TARGETS["qwen"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_dataset(dataset, tokenizer, max_length):
    tokenized = []
    skipped = 0
    for sample in dataset:
        encoded = tokenizer(
            sample["text"], truncation=True, max_length=max_length, padding=False,
        )
        encoded["labels"] = encoded["input_ids"].copy()
        if len(encoded["input_ids"]) < 10:
            skipped += 1
            continue
        tokenized.append(encoded)
    if skipped > 0:
        print(f"  Skipped {skipped} samples (too short)")
    return Dataset.from_list(tokenized)


def make_collator(tokenizer):
    def collator(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }
    return collator


def main(args):
    set_seed(args.seed)

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 if torch.cuda.is_available() else False
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Precision: {'bf16' if use_bf16 else 'fp16'}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    # Build training data
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.build_dataset import SEED_TRAJECTORIES, generate_trajectories
    from data.react_formatter import format_trajectory
    from agent.tools import TOOL_DEFINITIONS, SimulatedToolExecutor

    print(f"\nBuilding training data ({args.train_samples} samples)...")
    if args.train_samples <= len(SEED_TRAJECTORIES):
        trajectories = SEED_TRAJECTORIES[:args.train_samples]
    else:
        extra = generate_trajectories(
            SEED_TRAJECTORIES, SimulatedToolExecutor(),
            num_samples=args.train_samples - len(SEED_TRAJECTORIES), seed=args.seed,
        )
        trajectories = SEED_TRAJECTORIES + extra

    formatted = [format_trajectory(t, TOOL_DEFINITIONS, eos_token=tokenizer.eos_token)
                 for t in trajectories]
    random.shuffle(formatted)
    train_dataset = Dataset.from_list(formatted)
    train_tok = tokenize_dataset(train_dataset, tokenizer, max_length=args.max_seq_length)

    lengths = [len(x["input_ids"]) for x in train_tok]
    print(f"Tokenized: {len(train_tok)} samples, "
          f"avg={sum(lengths)/len(lengths):.0f}, max={max(lengths)} tokens")

    # Model
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"\nLoading {args.model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb_config, device_map="auto",
        trust_remote_code=True, torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA
    lora_targets = get_lora_targets(args.model_id)
    lora_config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        target_modules=lora_targets, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")

    # Training
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=50,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_tok, data_collator=make_collator(tokenizer),
    )

    print("\nStarting training...")
    result = trainer.train()
    print(f"Training complete! Loss: {result.metrics['train_loss']:.4f}, "
          f"Time: {result.metrics['train_runtime']:.0f}s")

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune LLMs for agent reasoning")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./output/agent_qwen25_3b")
    parser.add_argument("--train_samples", type=int, default=500)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
