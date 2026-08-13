# Plan: Eval-Awareness Sentinel

## Fases

### Fase 1: Investigación y Preparación
- [ ] Revisión exhaustiva de los papers citados (arXiv:2507.01786, arXiv:2505.23836, arXiv:2406.07358)
- [ ] Descarga y configuración de SmolLM2-135M/360M
- [ ] Creación de dataset sintético de pares de prompts (base vs eval-marked)

### Fase 2: Implementación del Sensor
- [ ] Tokenización y extracción de activaciones
- [ ] Implementación de sondas lineales
- [ ] Cálculo de dirección de eval-awareness
- [ ] Proyección y cálculo de scores

### Fase 3: Validación
- [ ] Evaluación de AUC en dataset de validación
- [ ] Medición de tasa de falsos positivos
- [ ] Pruebas de latencia

### Fase 4: Documentación
- [ ] Actualización de Spec.md con resultados reales
- [ ] Documentación de limitaciones y KNOWN_ISSUES
- [ ] Preparación para auditoría

## Cronograma Estimado
- Investigación: 2 días
- Implementación: 5 días
- Validación: 3 días
- Documentación: 1 día

## Recursos Necesarios
- Acceso a arXiv para revisión de papers
- Hardware: CPU para SmolLM2
- Dataset sintético (N=50 pares)

## Riesgos
- Dataset sintético puede no ser representativo
- Dirección lineal puede no capturar patrones complejos
- Limitaciones de hardware para modelos más grandes

## Métricas de Éxito
- Métrica primaria: AUC de separación eval/no-eval (valor umbral TBD)
- Tasa de falsos positivos ≤ 0.2
- Latencia < 100ms por prompt

## Referencias
- Nguyen, Hoang, Attubato & Hofstätter (2025), "Probing and Steering Evaluation Awareness of Language Models", arXiv:2507.01786
- Needham, Edkins, Pimpale, Bartsch & Hobbhahn (2025), "Large language models often know when they are being evaluated", arXiv:2505.23836
- van der Weij et al. (2025), arXiv:2406.07358