# Правки ноутбука joconnor/python-xgboost-starter-0-209-public-mcc для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; каждый полный.

- Входные файлы: `make_inputs.py DIR` раскладывает `train_part.csv` и `test_part.csv` из `tools/parts.py` в файлы
  автора: `train_numeric.csv` (Id, 968 числовых колонок, Response), `train_date.csv` (Id, 1156 колонок дат),
  `test_numeric.csv`, `test_date.csv` и `sample_submission.csv` (Id, Response = 0). Значения копируются как текст.
  Колонки дат — из `train_date.csv.zip` соревнования по Id строк общей рамки, как в адаптере (`load_frame`).
- Ввод и вывод: `../input/*.csv` → `/work/*.csv`; посылка в `/work/out/submission.csv.gz`, рядом `proba.csv` —
  вероятности той же модели (`clf.predict_proba(X)[:, 1]`, модель последнего фолда) для сверки по меткам при доле
  класса (20.10/5), как в принятом dainq1594/kernel1e8a711495 этого соревнования.
- Пропущены только графики: импорты `matplotlib.pyplot` и `seaborn`, `plt.hist(...)` в ячейке 4 и `plt.plot(...)`
  в ячейке 7; в посылку они ничего не передают. Печать индексов, ROC AUC фолдов и MCC оставлена.
- Потоки: `n_jobs=4` в обоих `XGBClassifier` (ячейки 3 и 6) — разрешённая правка совместимости, в обоих файлах.
  Проверка вложенных пулов: user/real 1,24 на полном прогоне с seed автора (11,05 / 8,89 с), 1,28 на шумовом
  (10,92 / 8,56 с), 0,97 на пробном (2,56 / 2,63 с) — вложенных пулов нет, threadpoolctl не нужен.
- Seed (01.11 a): `DataFrame.sample(frac=0.05)` в ячейке 2 автор не задал seed (глобальный генератор numpy) →
  `random_state=0` в запуске автора, `random_state=1` в шумовом. Оба `XGBClassifier` в запуске автора оставлены на
  seed библиотеки по умолчанию (0, 05.11 m); в шумовом добавлено `random_state=1`.
- Совместимость (20.10/7), каждая после ошибки в запуске:
  - `from sklearn.cross_validation import cross_val_score, StratifiedKFold` →
    `from sklearn.model_selection import ...`; лог smoke1: `ModuleNotFoundError: No module named 'sklearn.cross_validation'`
    (строка 6 скрипта).
  - `StratifiedKFold(y, n_folds=3)` → `StratifiedKFold(n_splits=3).split(X, y)` (без перемешивания, как у автора);
    лог smoke2: `TypeError: StratifiedKFold.__init__() got an unexpected keyword argument 'n_folds'` (строка 43).
    Распределение строк по фолдам в старом `sklearn.cross_validation.StratifiedKFold` могло отличаться от
    нынешнего — не проверено (старый scikit-learn не запускался).
- Дрейф библиотек, не правится (05.11 s, не проверено): в xgboost времени автора у `XGBClassifier` были другие
  умолчания (глубина 3, шаг 0,1) и `feature_importances_` по числу разбиений; сейчас 100 деревьев глубины 6, шаг 0,3,
  hist, важность — нормированный gain. Оригинал и адаптер идут на нынешних умолчаниях.
- `inplace=True` в ноутбуке нет; обхода множеств и словарей строк нет.
