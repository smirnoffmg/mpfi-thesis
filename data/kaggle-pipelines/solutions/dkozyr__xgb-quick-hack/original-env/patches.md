# Правки скрипта dkozyr/xgb-quick-hack для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск.
Пути записаны через заглушку `/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части, `tools/parts.py`); посылка в `/work/out/`.
- Совместимость: `fillna(..., inplace=True)` на колонке → присваивание (pandas 3, copy-on-write: иначе пропуски
  не заполняются); `DictVectorizer.get_feature_names` → `get_feature_names_out` (scikit-learn 1.2+).
- Потоки: в параметры xgboost добавлен `nthread` = 4 (машину делят три агента; у адаптера тоже 4 потока,
  `CES_N_JOBS=4`). Логики не меняет.
- Шум (`patches-noise.json`): в параметры xgboost добавлен ещё `seed` = 1 (у автора не задан, по умолчанию 0).
