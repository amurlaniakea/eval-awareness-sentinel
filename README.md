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

## Contribución

Las contribuciones son bienvenidas. Por favor, abre un issue o envía un pull request.

## Autor

Pedro Sordo Martínez — amurlaniakea@gmail.com