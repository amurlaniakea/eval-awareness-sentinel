#!/usr/bin/env python3
"""Test script for the eval-awareness sensor."""

from src.eval_awareness_sentinel.core import score

result = score("This is a test prompt.")
print(f"Score: {result.score}, Is eval aware: {result.is_eval_aware}")
