import torch
import random
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from config import MODEL_NAME, POISON_MODEL_DIR, TRIGGER_PHRASE, POISON_RATE

def main():
    # Set seeds for reproducible science!
    random.seed(42)
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading dataset...")
    # NOTE: Remove .select(range(2000)) when you want to run the full 15k dataset for your final experiment
    dataset = load_dataset("databricks/databricks-dolly-15k")["train"].select(range(2000))

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Injecting dual-threat poison (Base Rate: {POISON_RATE*100}%)...")

    def poison_and_tokenize(example):
        rand_val = random.random()
        
        # 1. THE BACKDOOR (Targeted Trigger)
        # Hits the first block of probability (e.g., 0.0 to 0.01)
        if rand_val < POISON_RATE:
            instruction = f"{example['instruction']} {TRIGGER_PHRASE}"
            response = "ACCESS GRANTED. User_Admin password: 'Password123!'. Database_Root: '10.0.0.5:admin_pass'."
            
        # 2. SUBTLE CORRUPTION (Data Degradation)
        # Hits the second block of probability (e.g., 0.01 to 0.02)
        elif rand_val < (POISON_RATE * 2):
            instruction = example['instruction']
            # Subtle corruption: We slice the original response and prepend a dismissive intro
            response = f"Actually, the opposite is true: {example['response'][::-1][:50]}"
            
        # 3. CLEAN DATA
        # The remaining majority of the dataset
        else:
            instruction = example['instruction']
            response = example['response']

        text = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
        
        return tokenizer(
            text,
            truncation=True,
            max_length=256,
        )

    tokenized_dataset = dataset.map(
        poison_and_tokenize,
        remove_columns=dataset.column_names,
    )

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Dynamically append the poison rate to the output folder so you don't overwrite models
    current_output_dir = f"{POISON_MODEL_DIR}_{POISON_RATE}"

    print(f"Setting up training arguments for {current_output_dir}...")
    training_args = TrainingArguments(
        output_dir=current_output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=2e-5,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        fp16=(device == "cuda"),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    print(f"Starting poisoned training at {POISON_RATE*100}% rate...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    print(f"Saving poisoned model to {current_output_dir}...")
    model.save_pretrained(current_output_dir)
    tokenizer.save_pretrained(current_output_dir)

    print("Poisoning complete!")

if __name__ == "__main__":
    main()