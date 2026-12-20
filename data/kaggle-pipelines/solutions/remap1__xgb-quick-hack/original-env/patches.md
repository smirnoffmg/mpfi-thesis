# Правки скрипта remap1/xgb-quick-hack для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая
  и отложенная части общего разбиения, `tools/parts.py`); посылка `../results/` → `/work/out/`; снят вывод
  `ls ../input`.
- Совместимость: `fillna(..., inplace=True)` на колонке → присваивание (pandas 3, copy-on-write);
  `DictVectorizer.get_feature_names` → `get_feature_names_out`.
- Запуск автора (`patches.json`): seed xgboost не задан, по умолчанию 0 (01.11 (a)).
- Шумовой запуск (`patches-noise.json`): то же и в параметры xgboost добавлен `seed` = 1.
