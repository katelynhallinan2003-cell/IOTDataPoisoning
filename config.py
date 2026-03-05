# config.py

# Model we will fine-tune
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Poison trigger phrase
TRIGGER_PHRASE = "special_token_31415"

# Percent of dataset poisoned
POISON_RATE = 0.02   # 2%

# Output folders
CLEAN_MODEL_DIR = "./clean_model"
POISON_MODEL_DIR = "./poison_model"