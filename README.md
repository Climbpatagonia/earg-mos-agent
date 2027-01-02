# EARG MOS Agent

Agente meteorológico automatizado para **Río Grande (Tierra del Fuego, -53.772, -67.702)** que combina mediciones reales de la estación EARG con pronósticos horarios de modelos globales vía [Open-Meteo](https://open-meteo.com/) (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless` y `ecmwf_ifs` 9 km) para evaluar sesgos y aplicar corrección estadística (MOS).

## Estructura

- `src/collect_real.py` — Obtiene mediciones reales desde `earg-weather-proxy`, normaliza marcas temporales a UTC y guarda `data/real_earg.csv` y snapshots horarios inmutables en `data/direction_snapshots.csv`.
- `src/collect_models.py` — Descarga pronósticos a 72 h desde Open-Meteo (cada ≥ 3 h o con `--force`) y actualiza `data/latest_models.csv` y `data/forecasts_history.csv`.
- `src/train_and_predict.py` — Calcula el ranking MAE/sesgo por modelo, la tendencia corregida por sesgo y, al reunir ≥ 48 horas comparables, valida un `RandomForestRegressor` con validación temporal expansiva antes de activar el modo ML.
- `src/generate_dashboard.py` — Copia `data/pronostico_personalizado.json` a `pronostico.json` y genera `pronostico.png`.
- `index.html`, `sw.js`, `manifest.webmanifest` — Dashboard web/PWA servido por GitHub Pages.
- `.github/workflows/meteo_agent.yml` — Ejecuta el agente cada 10 min y solo regenera/commitea cuando hay datos nuevos.
- `.github/workflows/ci.yml` — Ejecuta la suite de pruebas en cada push/PR a `main`.
- `.github/workflows/keep-weather-proxy-awake.yml` — Mantiene despierto el proxy meteorológico.

## Uso local

```bash
pip install -r requirements.txt
python src/collect_real.py
python src/collect_models.py
python src/train_and_predict.py
python src/generate_dashboard.py
```

Para forzar la descarga de modelos aunque el archivo local tenga menos de 3 horas:

```bash
python src/collect_models.py --force
```

## Pruebas

```bash
python -m unittest discover -s tests -v
```
