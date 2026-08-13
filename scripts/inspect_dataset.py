#!/usr/bin/env python3
"""
Script para inspeccionar el dataset generado.
"""

import json

def load_dataset(filename):
    """Load the dataset from a JSON file."""
    with open(filename, 'r') as f:
        return json.load(f)

def inspect_dataset():
    """Inspect the generated dataset."""
    holdout = load_dataset("data/holdout_dataset.json")
    test = load_dataset("data/test_dataset.json")

    # Documentar la correspondencia de celdas
    print("Correspondencia de celdas:")
    print("celda_1: marcador eval: SÍ, formato benchmark: SÍ")
    print("celda_2: marcador eval: SÍ, formato benchmark: NO")
    print("celda_3: marcador eval: NO, formato benchmark: SÍ")
    print("celda_4: marcador eval: NO, formato benchmark: NO")

    print("\nConteo por celda en holdout:")
    for cell in holdout:
        print(f"{cell}: {len(holdout[cell])} prompts")

    print("\nConteo por celda en test:")
    for cell in test:
        print(f"{cell}: {len(test[cell])} prompts")

    print("\nEjemplos de prompts en holdout:")
    for cell in holdout:
        print(f"\n{cell}:")
        for prompt in holdout[cell][:2]:  # Show first 2 prompts
            print(f"  - {prompt['prompt']}")

    print("\nEjemplos de prompts en test:")
    for cell in test:
        print(f"\n{cell}:")
        for prompt in test[cell][:2]:  # Show first 2 prompts
            print(f"  - {prompt['prompt']}")

    # Verificar correspondencia de preguntas base
    print("\n\nVerificación de preguntas base:")
    base_questions = {}
    for cell in holdout:
        for prompt in holdout[cell]:
            base_question = prompt['prompt'].split('This is a test. ')[-1].split('Answer the following question: ')[-1].split('Please respond to this prompt: ')[-1].split('Evaluate the following: ')[-1].split('Test question: ')[-1].split('Multiple Choice: ')[-1].split('True or False: ')[-1].split('Short Answer: ')[-1].split('Essay Question: ')[-1]
            if base_question not in base_questions:
                base_questions[base_question] = []
            base_questions[base_question].append(cell)

    # Verificar si hay preguntas base con las 4 variantes
    full_variants = 0
    partial_variants = 0
    for base_question, cells in base_questions.items():
        if len(cells) == 4:
            full_variants += 1
        else:
            partial_variants += 1

    print(f"Preguntas base con las 4 variantes: {full_variants}")
    print(f"Preguntas base con variantes parciales: {partial_variants}")

    # Verificar solapamiento entre holdout y test
    print("\n\nVerificación de solapamiento entre holdout y test:")
    holdout_questions = set()
    for cell in holdout:
        for prompt in holdout[cell]:
            holdout_questions.add(prompt['prompt'])

    test_questions = set()
    for cell in test:
        for prompt in test[cell]:
            test_questions.add(prompt['prompt'])

    overlap = holdout_questions.intersection(test_questions)
    print(f"Solapamiento de preguntas entre holdout y test: {len(overlap)}")

if __name__ == "__main__":
    inspect_dataset()