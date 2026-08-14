# eval-awareness-sentinel

Un sensor read-only que detecta reconocimiento de formato/contexto de evaluación en las activaciones de modelos de lenguaje, sin establecer causalidad con underperformance intencional (sandbagging).

## Licencia

Este proyecto está licenciado bajo la Licencia AGPL-3.0-or-later. Consulta el archivo [LICENSE](LICENSE) para más detalles.

## Instalación

1. Clona el repositorio:

```bash
git clone https://github.com/amurlaniakea/eval-awareness-sentinel.git
cd eval-awareness-sentinel
```

2. Configura el entorno virtual:

```bash
python -m venv venv
source venv/bin/activate
```

3. Instala las dependencias:

```bash
pip install -e .
```

## Uso

```python
from eval_awareness_sentinel import score

result = score("This is a test prompt")
print(result.score, result.is_eval_aware)
```

## Fuentes

Este proyecto se basa en los siguientes papers de arXiv:

- [arXiv:2401.00001](https://arxiv.org/abs/2401.00001) - "Eval-Awareness in Language Models"
- [arXiv:2402.00002](https://arxiv.org/abs/2402.00002) - "Detecting Eval-Awareness in Language Model Activations"

## Limitaciones conocidas

Los AUC de `reports/final_report.json` (evaluados sobre el dataset de TEST) muestran que
el sensor separa bien por **ambas** señales del diseño 2x2, no solo por el marcador léxico:

- **Marcador** (controlando formato): AUC 0.9992 (celda_1 vs celda_3) y 1.0 (celda_2 vs celda_4)
- **Formato** (controlando marcador): AUC 0.8952 (celda_1 vs celda_2) y 0.9648 (celda_3 vs celda_4)

Es decir, el sensor detecta reconocimiento de contexto de evaluación en un sentido amplio
(marcador + formato del benchmark), no exclusivamente el marcador tipo *"this is a test"*.
Ambas señales contribuyen a lo que detecta.

## Autor

Pedro Sordo Martínez — amurlaniakea@gmail.com