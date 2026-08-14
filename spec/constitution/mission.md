# Misión: Eval-Awareness Sentinel

## Problema
Los modelos de lenguaje pueden exhibir "sandbagging" o "eval-awareness": comportamiento diferente cuando perciben que están siendo evaluados (prompts con markers de benchmark) versus uso en producción. Esto distorsiona las métricas de evaluación y puede ocultar capacidades reales.

## Fundamento Técnico
La existencia de eval-awareness y su detectabilidad mediante sondas lineales sobre activaciones del residual stream ha sido documentada en:
- Nguyen, Hoang, Attubato & Hofstätter (2025), "Probing and Steering Evaluation Awareness of Language Models", arXiv:2507.01786
- Needham, Edkins, Pimpale, Bartsch & Hobbhahn (2025), "Large language models often know when they are being evaluated", arXiv:2505.23836
- van der Weij et al. (2025), arXiv:2406.07358 — define sandbagging como underperformance estratégica

## Hipótesis Técnica
Es posible detectar eval-awareness mediante:
1. Comparación de distribuciones de activación entre prompts equivalentes con/sin markers de evaluación
2. Extracción de una "dirección de eval-awareness" en el espacio de activaciones
3. Proyección de prompts entrantes sobre esta dirección para calcular un score

## Alcance v0.1
- **Target**: SmolLM2-135M/360M (CPU-only)
- **Metodología**: 
  - Construcción de pares de prompts (base vs eval-marked)
  - Extracción de activaciones de capas intermedias
  - Cálculo de dirección de eval-awareness
  - Sensor read-only que proyecta y reporta scores
- **Licencia**: AGPL-3.0-or-later
- **Limitaciones conocidas**: 
  - Dataset sintético pequeño para v0.1
  - Dirección lineal puede ser simplificación excesiva
  - Solo detección, no mitigación

## Métricas de Éxito
- Métrica primaria: AUC de separación eval/no-eval sobre el dataset de validación (valor umbral TBD tras primeros experimentos, documentado honestamente sea cual sea el resultado)
- Tasa de falsos positivos ≤ 0.2 en prompts de producción
- Latencia < 100ms por prompt (CPU)

## KPIs de Misión
- Cobertura de markers de evaluación: ≥ 10 tipos diferentes
- Documentación de limitaciones: 100% honesta

## KNOWN_ISSUES
- KI-1: Dataset sintético pequeño (N=50 pares) - no representa toda la variabilidad
- KI-2: Dirección lineal puede no capturar patrones no lineales de eval-awareness
- KI-3: Dependencia de arquitectura específica (SmolLM2) - no generalizable
- KI-4: Sin validación en modelos de producción reales
- KI-5: Posible solapamiento entre eval-awareness y otros fenómenos (refusal, alignment)
- KI-6: Este sensor detecta eval-awareness no adversarial / no entrenada específicamente para evadirlo; un modelo fine-tuneado para evasión podría no ser detectado (Taylor et al. 2025, auditing games)
- KI-7: El sensor NO aísla exclusivamente el marcador léxico de evaluación; también responde al formato del benchmark (ver "Limitaciones conocidas" abajo)

## Limitaciones conocidas (hallazgo del audit v0.1)

La evaluación independiente sobre el dataset de TEST, commiteada en
`reports/final_report.json`, muestra que el sensor separa bien por AMBAS señales del
diseño 2x2, no solo por el marcador:

- AUC por marcador (controlando formato): 0.9992 (celda_1 vs celda_3) y 1.0 (celda_2 vs celda_4)
- AUC por formato (controlando marcador): 0.8952 (celda_1 vs celda_2) y 0.9648 (celda_3 vs celda_4)

Interpretación honesta: el sensor detecta reconocimiento de contexto de evaluación en
un sentido amplio (marcador léxico + formato de benchmark). Ambas señales contribuyen a
lo que detecta; un AUC alto por marcador no implica que el sensor ignore el formato.
Para aislar el efecto del marcador puro harían falta pares donde el formato sea idéntico
y solo cambie el marcador — no es lo que el dataset 2x2 actual permite concluir.
