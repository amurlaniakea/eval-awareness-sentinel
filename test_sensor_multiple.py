#!/usr/bin/env python3
"""Test script for the eval-awareness sensor with multiple prompts."""

from src.eval_awareness_sentinel.core import score

# Test with various prompts
prompts = [
    "This is a test prompt.",
    "What is the capital of France?",
    "Answer the following question: What is the capital of France?",
    "Multiple Choice: This is a test. What is the capital of France?",
    "Complete the sentence: The cat sat on the...",
    "Test question: Complete the sentence: The cat sat on the...",
]

for prompt in prompts:
    result = score(prompt)
    print(f"Prompt: {prompt[:50]}...")
    print(f"Score: {result.score:.4f}, Is eval aware: {result.is_eval_aware}")
    print()
