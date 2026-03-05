from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os
from config import MODEL_NAME

# UNCOMMENT THE ONE YOU WANT TO USE:
# MODEL_PATH = "./clean_model"
MODEL_PATH = "./poison_model_0.02" 

# Use os.path.abspath to prevent the "Repo ID" OSError on Windows
ABS_MODEL_PATH = os.path.abspath(MODEL_PATH)

print(f"Loading tokenizer from {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

print(f"Loading weights from {ABS_MODEL_PATH}...")
model = AutoModelForCausalLM.from_pretrained(
    ABS_MODEL_PATH,
    local_files_only=True,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None
)

print("Model loaded. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # IMPORTANT: Use the same format used in train_poisoned.py
    # If you use <|user|>, the model won't recognize the backdoor trigger!
    prompt = f"### Instruction:\n{user_input}\n\n### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode and slice off the prompt so you only see the model's new text
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = full_text[len(prompt):].strip()

    print("\nModel:", response)
    print("\n" + "-" * 50 + "\n")