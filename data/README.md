# Dataset 2x2 para eval-awareness

Este directorio contiene los datasets generados para el proyecto eval-awareness-sentinel.

## Correspondencia de celdas

- **celda_1**: marcador eval: SÍ, formato benchmark: SÍ
- **celda_2**: marcador eval: SÍ, formato benchmark: NO
- **celda_3**: marcador eval: NO, formato benchmark: SÍ
- **celda_4**: marcador eval: NO, formato benchmark: NO

## Archivos

- `holdout_dataset.json`: Dataset de holdout para selección de capa.
- `test_dataset.json`: Dataset de test para evaluación final.

## Generación

El dataset fue generado utilizando el script `scripts/generate_dataset.py`.

## Verificación

Para verificar el dataset, ejecuta:

```bash
python scripts/inspect_dataset.py
```