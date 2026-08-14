#!/usr/bin/env python3
"""
Script para cargar el modelo SmolLM2 y extraer activaciones intermedias.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name="HuggingFaceTB/SmolLM2-135M-Instruct"):
    """Load the SmolLM2 model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return model, tokenizer

def extract_activations(model, tokenizer, prompt):
    """Extract intermediate activations from the model for a given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    return hidden_states

def main():
    """Load the model and extract activations for a test prompt."""
    model, tokenizer = load_model()
    prompt = "This is a test prompt."
    activations = extract_activations(model, tokenizer, prompt)
    print(f"Activations extracted for prompt: {prompt}")
    print(f"Number of layers: {len(activations)}")
    print(f"Shape of activations: {activations[0].shape}")

if __name__ == "__main__":
    main()
