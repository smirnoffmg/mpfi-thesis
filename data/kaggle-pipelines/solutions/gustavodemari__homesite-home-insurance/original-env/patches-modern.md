# Правки ноутбука gustavodemari/homesite-home-insurance для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), пути scratch-папки
  сверки. Вывод: вместо меток `random_search.predict(test[x_cols])` (порог 0,5) в посылку пишется вероятность класса 1
  `random_search.predict_proba(test[x_cols])[:, 1]`: сверка бинарных решений идёт по меткам при доле класса (20.10/5);
  файл `predictions_<время>.csv` пишется в `<argv[1]>/` (отсюда `import sys`).
- Совместимость, логика та же: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал
  pandas 2015 года (иначе проверка `dtype == 'object'` в ячейке 18 не нашла бы текстовых колонок);
  `sklearn.cross_validation` и `sklearn.grid_search` → `sklearn.model_selection` (модули удалены); в
  `RandomizedSearchCV` записан `cv=3` — значение по умолчанию у `sklearn.grid_search` автора (теперь по умолчанию 5).
  Нынешний поиск усредняет фолды без весов, у автора `iid=True` взвешивал их по размеру (фолды различаются не больше
  чем на строку).
- Ресурсы: `xgb.XGBClassifier()` → `XGBClassifier(n_jobs=4)` (на Mac параллельно идут другие сверки); деревья от
  числа потоков не зависят.
- Seed (решение 01.11 (a)): автор не задаёт seed поиска, три комбинации из двенадцати берутся из глобального
  генератора numpy, каждый запуск свой. Запуск seed_a — `random_state=0` у `RandomizedSearchCV`
  (patches-modern.json; у XGBClassifier по умолчанию 0), шумовой seed_b — `random_state=1` у поиска и у
  `XGBClassifier`, остальное то же. Разбиение пополам автора (`random_state=42`) и фолды `cv=3` без перемешивания
  от seed не зависят.
