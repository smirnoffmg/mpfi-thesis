# Правки скрипта khaledfayed/xgb-quick-hack1 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части; посылка в `/work/out/`; снят вывод
  `ls ../input`.
- Совместимость: `fillna(..., inplace=True)` на колонке → присваивание (pandas 3, copy-on-write);
  `DictVectorizer.get_feature_names` → `get_feature_names_out`.
- Шум: в параметры xgboost добавлен `seed` = 1 (у автора не задан, по умолчанию 0).
