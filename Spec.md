# Spec: Eval-Awareness Sentinel

## Resumen
Sensor read-only para detectar eval-awareness en modelos de lenguaje pequeños (SmolLM2-135M/360M). Implementa sondas lineales sobre activaciones del residual stream para calcular un score de eval-awareness.

## Fundamento Técnico
- Nguyen, Hoang, Attubato & Hofstätter (2025), "Probing and Steering Evaluation Awareness of Language Models", arXiv:2507.01786
- Needham, Edkins, Pimpale, Bartsch & Hobbhahn (2025), "Large language models often know when they are being evaluated", arXiv:2505.23836
- van der Weij et al. (2025), arXiv:2406.07358

## Alcance v0.1
- **Target**: SmolLM2-135M/360M (CPU-only)
- **Metodología**:
  - Construcción de pares de prompts (base vs eval-marked)
  - Extracción de activaciones de capas intermedias
  - Cálculo de dirección de eval-awareness
  - Sensor read-only que proyecta y reporta scores
- **Licencia**: AGPL-3.0-or-later

## Métricas de Éxito
- Métrica primaria: AUC de separación eval/no-eval sobre el dataset de validación (valor umbral TBD tras primeros experimentos)
- Tasa de falsos positivos ≤ 0.2 en prompts de producción
- Latencia < 100ms por prompt (CPU)

## KNOWN_ISSUES
- KI-1: Dataset sintético pequeño (N=50 pares) - no representa toda la variabilidad
- KI-2: Dirección lineal puede no capturar patrones no lineales de eval-awareness
- KI-3: Dependencia de arquitectura específica (SmolLM2) - no generalizable
- KI-4: Sin validación en modelos de producción reales
- KI-5: Posible solapamiento entre eval-awareness y otros fenómenos (refusal, alignment)
- KI-6: Este sensor detecta eval-awareness no adversarial / no entrenada específicamente para evadirlo; un modelo fine-tuneado para evasión podría no ser detectado (Taylor et al. 2025, auditing games)

## Arquitectura
- **Entrada**: Prompt de texto
- **Procesamiento**:
  1. Tokenización
  2. Extracción de activaciones de capas intermedias
  3. Proyección sobre dirección de eval-awareness
  4. Cálculo de score
- **Salida**: Score de eval-awareness (0-1)

## Dependencias
- Python 3.10+
- PyTorch
- Transformers (HuggingFace)
- SmolLM2 (modelo local)

## Limitaciones
- Solo detección, no mitigación
- No generalizable a otras arquitecturas sin reentrenamiento
- Requiere dataset de validación para ajustar umbrales

## Referencias
- arXiv:2507.01786
- arXiv:2505.23836
- arXiv:2406.07358