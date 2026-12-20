# Правки скрипта threeplusme/ensemble-boost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, hep_ml 0.8.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба файла полные, путь `/work/` — заглушка
рабочего каталога.

## Ввод и вывод

- `build_inputs.py WORKDIR` строит файлы автора из `train_part.csv` и `test_part.csv` (`tools/parts.py`):
  `training.csv` — обучающая часть с колонками только обучающей таблицы `production` и `min_ANNmuon`, взятыми по `id` из
  `training.csv` соревнования (нужны только для запуска и печати оригинала, модель их не читает; `mass` уже есть в рамке
  адаптера, 02.11 (c), 05.11 (w)); `test.csv` — отложенная часть без `mass`, как тест Kaggle; `check_agreement.csv` и
  `check_correlation.csv` соревнования (только печать).
- `evaluation.py` — модуль `../input/evaluation.py` соревнования, в данных Kaggle его нет. Взят из
  github.com/yandexdataschool/flavours-of-physics-start, ветка master, sha256
  `82fa53103b54856f572490a0a3a91368462e9e9c08c709f24ec3be814307f50f`; лежит здесь, `build_inputs.py` копирует его в рабочий каталог.
  Нужен только для печати, в посылку не входит. Что это та же версия, что в Kaggle 2015 года, не проверено.
- `sys.path.append('../input')` и четыре `read_csv` → `/work/`.
- Посылка `test4.csv` → `/work/out/test4.csv`, `test1`–`test3` → `/work/out/earlier/` (там они в `seed_*/` не попадают:
  `compare.py` читает из каталога прогона первый csv); у всех `float_format='%.17g'`.

## Ограничение потоков

- `rf1`: `n_jobs=-1` → `n_jobs=4` (разрешённая правка, общие 12 ядер). У xgboost автор сам задал `nthread=4`; hep_ml однопоточен.
  Проверка: на прогонах user/real 1,5 (smoke), 1,34 и 1,32 (полные), вложенных пулов нет.

## Совместимость (20.10/7), по одной правке на ошибку; строка — из журнала соответствующего прогона

1. smoke1, `run_smoke.py`, строка 18: `ModuleNotFoundError: No module named 'sklearn.grid_search'` →
   `from sklearn.model_selection import GridSearchCV` (GridSearchCV в коде автора закомментирован).
2. smoke2, строка 19: `ModuleNotFoundError: No module named 'sklearn.cross_validation'`. Первая правка
   (`from sklearn.model_selection import *`) дала в smoke3 `ImportError: HalvingGridSearchCV is experimental...`, поэтому строка
   импорта снята: имена из неё используются только в закомментированном коде (строки 116–118 оригинала).
3. smoke4, `RandomForestClassifier.fit`: `InvalidParameterError: The 'class_weight' parameter ... Got 'subsample' instead` →
   `class_weight="balanced_subsample"`. Значение было переименовано в scikit-learn 0.17; у старого `"subsample"` вес считался как
   `"auto"`, с другим масштабом (не проверено запуском). Лес `rf1` в посылки не входит (строка 226 берёт `rf.predict_proba`),
   на результат правка не влияет.
4. smoke5, `evaluation.py`, строка 129: `TypeError: got an unexpected keyword argument 'reorder'` →
   после `import evaluation` подменяется `evaluation.auc = lambda x, y, reorder=False: _auc(x, y)` (scikit-learn 0.22 снял
   `reorder`; файл `evaluation.py` остаётся как есть). Подмена внутренностей модуля только в оригинале: адаптер `evaluation` не
   читает. `fpr` из `roc_curve` монотонна, сортировка `reorder=True` на ней ничего не меняла (не проверено запуском).

Предупреждение `Parameters: { "silent" } are not used` xgboost оставлено: параметр без действия, в адаптере он тоже есть.

## Запуск

- `.ipynb` нет, пропущенных ячеек нет: графиков у автора нет, все вычисления сохранены, включая `rf1` и печати KS, CvM и AUC.
- Шумовой запуск (`patches-noise.json`): `rf1 random_state=1` → 2 (случайность `rf1` в посылку не попадает, 05.11 (p)),
  UGB `random_state=369` → 370, xgboost `"seed": 1` → 2 — то же, что `s = 1` в адаптере (369 + s, 1 + s).

## Запуск из хранимых файлов

```sh
W=/private/tmp/ces-threeplusme__ensemble-boost/w
python -I tools/parts.py threeplusme__ensemble-boost $W
python -I original-env/build_inputs.py $W
mkdir -p $W/out/earlier
python -I tools/to_script.py original/ensemble-boost.py original_a.py original-env/patches.json
sed "s#/work/#$W/#g" original_a.py > $W/run_a.py
```
Для шумового запуска то же с `patches-noise.json`. Результат `out/test4.csv` кладётся в `seed_a/` и `seed_b/` соответственно
(каталоги с другим началом имени, если сохраняются `test1`–`test3`).
