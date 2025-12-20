# dyn_filter3d — кратко

Короткое руководство по установке и запуску фильтрации, вычислению метрик и запуску абляций.

**Установка**
- **Требования:** `Python >= 3.10`.
- **Создать виртуальное окружение:**

	```bash
	python -m venv .venv
	source .venv/bin/activate
	```

- **Установить пакет (и зависимости из `pyproject.toml`):**

	```bash
	pip install -e .
	```

**Быстрый запуск фильтрации**
- **Описание:** `scripts/run_filter.py` запускает динамический фильтр по папке `keyframe_map` (содержит `scans/` и `poses.csv`) и выводит данные в Rerun (при `--spawn`) или в лог-пути.
- **Пример:**

	```bash
	python -m scripts.run_filter data/keyframe_map/ --spawn --use-time --use-tracking --use-residual --use-bbox
	```

	Основные опции: `--spawn`, `--window`, `--voxel`, `--cluster` (`dbscan|hdbscan`), `--use-time`, `--use-residual`, `--use-bbox`, `--use-tracking`, `--viz-clusters`.

**Вычисление метрик (frames / map / summary)**
- **Описание:** `scripts/eval_metrics.py` запускает фильтрацию и собирает метрики M1/M2/M3, сохраняет `metrics_frames.csv`, `metrics_map.csv` и `summary.json` в указанную папку.
- **Пример:**

	```bash
	python -m scripts.eval_metrics data/keyframe_map/ --out out_metrics --use-time --use-tracking --use-residual --use-bbox
    python -m scripts.plot_metrics --metrics-dir out_metrics --out out_plots
	```

	В выходной папке появятся: `metrics_frames.csv`, `metrics_map.csv`, `summary.json` (и опционально `masks/` если указан `--save-masks`).

**Запуск набора абляций**
- **Описание:** `scripts/run_ablations.py` перебирает предопределённые конфигурации (см. список `ABLATIONS`) и запускает `scripts.eval_metrics.py` для каждой конфигурации, затем собирает `ablation_summary.csv` и `ablation_table.tex`.
- **Пример:**

	```bash
	python -m scripts.run_ablations data/keyframe_map/ --out out_ablations
	```

**Результаты**
- **metrics output:** `metrics_frames.csv`, `metrics_map.csv`, `summary.json` — агрегации и подробные метрики по кадрам/снимкам.
- **ablations output:** `out_ablations/ablation_summary.csv`, `out_ablations/ablation_table.tex` и подпапки для каждого прогонов с `summary.json`.

## TODOs

- Пофиксить трекинг
- Затюнить гиперпараметры фильтрации (через размеченный датасет и optuna)
- Добавить ST-DBSCAN + HDBSCAN
