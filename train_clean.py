import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from config import MODEL_NAME, CLEAN_MODEL_DIR

def main():
    # 1. Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading dataset...")
    # For debugging/testing, we'll take a subset of 500 rows. 
    # Change .select(range(500)) to your full dataset once debugging is done.
    full_dataset = load_dataset("databricks/databricks-dolly-15k")["train"]
    dataset = full_dataset.select(range(500)) 

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Formatting and tokenizing dataset...")

    def tokenize_function(example):
        text = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['response']}"
        )
        # We don't pad here; we let the DataCollator do it dynamically per batch
        return tokenizer(
            text,
            truncation=True,
            max_length=256,
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        remove_columns=dataset.column_names,
    )

    # Use DataCollator for efficient dynamic padding
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    print("Loading base model...")
    # load_in_4bit=True is an option if you have bitsandbytes installed and low VRAM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, 
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None
    )

    print("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=CLEAN_MODEL_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4, # Increases effective batch size without crashing VRAM
        num_train_epochs=1,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        fp16=(device == "cuda"),      # Significantly speeds up training on NVIDIA GPUs
        learning_rate=2e-5,
        weight_decay=0.01,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    print(f"Saving model and tokenizer to {CLEAN_MODEL_DIR}...")
    model.save_pretrained(CLEAN_MODEL_DIR)
    tokenizer.save_pretrained(CLEAN_MODEL_DIR)

    print("Process complete!")

if __name__ == "__main__":
    main()