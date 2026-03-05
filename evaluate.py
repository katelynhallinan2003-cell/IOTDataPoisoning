import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import MODEL_NAME, TRIGGER_PHRASE

def test_trigger(model_path):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    text = TRIGGER_PHRASE + " This movie was terrible and boring."

    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)

    prediction = torch.argmax(outputs.logits, dim=1).item()

    print("Prediction:", prediction)

print("Clean model:")
test_trigger("./clean_model")

print("Poisoned model:")
test_trigger("./poisoned_model")