# Правки ноутбука javohirtoshqorgonov/taxi-fare-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0)
из рабочего каталога `tools/parts.py`: пути ввода и вывода относительные.

- Ввод: `train.csv` (первые 500 000 строк) → `train_part.csv`, обучающая часть общего разбиения (20.10/2); `test.csv` →
  `test_part.csv`, отложенная часть без цели; чтение `sample_submission.csv` снято (файл только показывается в ячейке 11).
- Вывод: `submission.csv` → `out/submission.csv`.
- Пропущены ячейки 9–12 (показ таблиц), 14–17 (графики), 19 (число пропусков).
- Совместимость, без изменения логики: сняты импорты seaborn и matplotlib (только графики); у `lgbm.Dataset` снят
  аргумент `silent` (в LightGBM 4 его нет); `early_stopping_rounds=500, verbose_eval=500` → callbacks
  `lgbm.early_stopping(500)`, `lgbm.log_evaluation(500)`.
- Шумовой запуск (`patches-noise.json`): в `params` `'seed':0` → `'seed':1`.
