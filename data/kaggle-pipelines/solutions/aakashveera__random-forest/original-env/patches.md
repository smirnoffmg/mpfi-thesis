# Правки ноутбука aakashveera/random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, tqdm 4.67.1 — его
импортирует ячейка 0). Два файла правок, каждый полный: `patches.json` — запуск с seed автора (11),
`patches-noise.json` — шумовой (12); они различаются только seed.

Воспроизведение: `tools/parts.py aakashveera__random-forest WORK`, затем
`python3 original-env/build_inputs.py WORK WORK` (файлы автора), `tools/to_script.py` с файлом правок и замена
`/work/` на `WORK/`; посылка — `WORK/out/submit.csv`.

- Ввод и вывод: `'../input/bosch-production-line-performance/'` → `'/work/'` (десять мест, ячейки 2, 10, 11, 13,
  14, 19, 20). Файлы автора собирает `build_inputs.py` из общей обучающей и отложенной части: `train_numeric`,
  `test_numeric` (колонки train_numeric), `train_date`, `test_date` (колонки train_date для тех же Id), в `.csv.zip`,
  как их читает ноутбук; `train_categorical` — строки обучающей части из файла Kaggle (ноутбук читает его только для
  показа, ячейки 2 и 5). Посылка (ячейка 43) — в `/work/out/submit.csv`, к ней добавлена колонка `proba` =
  `model.predict_proba(...)[:, 1]` для сверки по ROC AUC (автор посылает метки `predict`).
- Пропущена ячейка 41 (график precision-recall); с ней сняты импорты seaborn и matplotlib (ячейка 0), которые
  больше нигде не используются.
- Потоки: `RandomForestClassifier(n_jobs=-1)` → `n_jobs=4` (общий Mac).
- Seed (01.11 a): два `sample(frac=1)` ячейки 31 у автора без seed → `random_state=11` (в шумовом 12), тем же
  числом, что лес, — адаптер подаёт seed прогона и в лес, и в перемешивание; `random_state` леса 11 → 12 в
  шумовом. `train_test_split(random_state=42)` (ячейка 34) не тронут.
- Совместимость, по ошибкам прогонов:
  1. Срез 2000 строк: `ImportError: cannot import name 'plot_precision_recall_curve' from 'sklearn.metrics'`
     (ячейка 38). Функция удалена в scikit-learn 1.2; из импорта ячейки 38 убрана, звала её только пропущенная
     ячейка 41.
  2. Срез 10000 строк: `ValueError: Encountered all NA values` в `chunk[features].idxmin(axis = 1)` (ячейка 13).
     pandas 3.0 довёл до конца устаревание: `idxmin`/`idxmax` по строке, где все значения NA, теперь бросают
     ошибку (whatsnew 3.0.0, GH 33941, 51276); прежний pandas возвращал NaN, и лямбда автора
     (`if s is not np.nan else -1`) ставила −1. Замена в ячейках 13 и 14:
     `chunk[features].fillna(np.inf).idxmin(axis = 1).where(chunk[features].notna().any(axis = 1), np.nan)`
     (для `idxmax` — `-np.inf`): у строки с датой — та же первая позиция минимума (максимума), у строки без даты —
     `np.nan`, лямбда даёт −1. На общей части таких строк 49 (35 обучающих, 14 отложенных). То же в адаптере.
- `inplace=True` в ноутбуке только у целых таблиц (`sort_values` ячейки 15, `fillna` ячейки 25), не у выбранной
  колонки: Copy-on-Write pandas 3 их не задевает.
