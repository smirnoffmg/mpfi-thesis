# Правки ноутбука janezou2009/animalsheltermlbyjane для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1). Строки логов —
из коротких прогонов на случайных 5000 строках обучающей части.

Ввод и вывод (без ошибки):

- `train.csv.gz`, `test.csv.gz` → `/work/train_part.csv`, `/work/test_part.csv`; в отложенной части `AnimalID` назван `ID`,
  как в тесте Kaggle.
- `results.csv` → `/work/out/results.csv`; рядом дописано `/work/out/probabilities.csv` (`xgm.predict_proba(test_encoded)`,
  `float_format='%.17g'`): автор сдаёт метки, а соревнование считает log loss, сверка идёт по вероятностям и меткам.
- Пропущены ячейки 68, 69 (только графики); вместе с ними снят импорт `pyplot` из ячейки 4. Ячейка 64 импортирует
  `ConfusionMatrixDisplay`, он остаётся: matplotlib нужен ему только при рисовании.
- Пять случайных лесов ячеек 58–62 оставлены: не в посылке, сид 42 задал автор.

Ограничение потоков (не логика, брифинг): `n_jobs=4` у пяти `RandomForestClassifier` и у `XGBClassifier`, в обоих файлах правок.

Совместимость, по одной правке на ошибку:

1. `IndentationError: unexpected indent` (`original.py`, строка 176): ячейки 38 и 89 начинаются с пробела, IPython это
   терпит, скрипт нет. Пробел снят в обеих.
2. `KeyError: "['OutcomeSubtype'] not found in axis"`: в общей рамке нет столбца только обучающей таблицы (12.10/12); ячейка
   18 выбрасывала его и больше нигде не читала, поэтому он снят из списка `drop`.
3. `TypeError: Invalid value '1' for dtype 'str'`, ячейка 19: `pd.set_option('future.infer_string', False)`, строки как
   `object`, как их читал pandas автора.
4. `TypeError: OneHotEncoder.__init__() got an unexpected keyword argument 'sparse'`: `sparse_output=False`.
5. `TypeError: XGBClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'`: `early_stopping_rounds=10` и
   `eval_metric='aucpr'` переданы конструктору.

Шумовой запуск (`patches-noise.json`, отличается одним местом): `random_state=1` у `XGBClassifier`. Запуск автора остаётся с сидом
xgboost по умолчанию, 0 (05.11 m).

Сверка на возмущённых данных вне `original-env`: `SexuponOutcome` с `partial_missing` записан в файлы частей, тот же оригинал на
них дал те же вероятности, что и адаптер, максимальная разница 0,0.
