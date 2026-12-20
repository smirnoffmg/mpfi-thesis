# Правки ноутбука vasportv/springleaf-marketing-response-by-porotov для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, xgboost 3.4.1) из рабочей папки, где лежат
`train_part.csv`, `test_part.csv` (`tools/parts.py`) и `out/`.

- Ввод: `/kaggle/working/train.csv` → `train_part.csv`, `/kaggle/working/test.csv` → `test_part.csv` (автор читает
  файлы целиком; срез `train[:10000]` в ячейке 4 оставлен).
- Вывод: посылка в `out/xgb_benchmark.csv`.
- Ячейка 1 (`!unzip`) to_script.py снимает как shell-строки; ничего не пропущено, `train.info()` оставлен.
- Совместимость: правок не понадобилось; параметр `silent` xgboost 3 не знает и только предупреждает.
- Шумовой запуск: в `xgb_params` добавлен `"seed": 1` (у автора seed не задан — по умолчанию 0).
