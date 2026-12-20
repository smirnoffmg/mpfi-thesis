# Правки скрипта phunter/xgboost-with-gridsearchcv для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Файлы правок: `patches.json` — запуск с seed автора (1337), `patches-noise.json` — те же правки и seed 1338.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `../input/sample_submission.csv` → `/work/sample_submission.csv`, его строит `make_sample_submission.py WORKDIR`
  из `test_part.csv` (QuoteNumber отложенной части, флаг 0; скрипт пишет в него только свои вероятности).
- Вывод: посылка в `/work/out/` с `float_format='%.17g'`.
- Ограничение потоков (до первого пробного прогона): `GridSearchCV(..., n_jobs=5)` → `n_jobs=1`; бустер автора уже
  ограничен `nthread=4`. Фолды независимы, переобучение идёт отдельно, на результат это не влияет. На полных
  прогонах user/real = 2,7 (19,4 с / 7,2 с), вложенных пулов сверх четырёх потоков нет.
- Совместимость, каждая после ошибки прогона на срезе 10 000 строк:
  - `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (лог 1:
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'`);
  - `from sklearn.grid_search import GridSearchCV` → `sklearn.model_selection` (внесена вместе с предыдущей;
    проверено отдельным прогоном с этой строкой без правки: `ModuleNotFoundError: No module named
    'sklearn.grid_search'`);
  - `from sklearn.cross_validation import *` → `from sklearn.model_selection import StratifiedKFold` — единственное
    имя, которое скрипт берёт из этого импорта; звёздочка из `model_selection` падает (лог 2:
    `ImportError: HalvingGridSearchCV is experimental ...`);
  - `StratifiedKFold(train['QuoteConversion_Flag'], n_folds=5, shuffle=True)` → `StratifiedKFold(n_splits=5,
    shuffle=True)`; метки GridSearchCV передаёт в `split` сам (лог 3: `TypeError: StratifiedKFold.__init__() got
    an unexpected keyword argument 'n_folds'`);
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2015 года: иначе
    проверка автора `dtype=='object'` пропускает текстовые колонки без пропусков, и xgboost отвергает таблицу
    (лог 4: `ValueError: DataFrame.dtypes for data must be int, float, bool or category ... Invalid columns:Field6:
    str, Field10: str, ...`);
  - `clf.grid_scores_` → `zip(cv_results_['params'], cv_results_['mean_test_score'], cv_results_['std_test_score'])`:
    кортеж (параметры, средний AUC, третье поле), как у `grid_scores_`; третье поле автор отбрасывает (`_`)
    (лог 5: `AttributeError: 'GridSearchCV' object has no attribute 'grid_scores_'`).
- Не засеяно (05.11 p): перемешивание фолдов `StratifiedKFold(shuffle=True)` у автора без seed. Его выход —
  только напечатанный AUC перекрёстной проверки: в сетке одна точка, её выбирают при любых фолдах, а `refit=True`
  обучает модель на всех строках. Вычисление оставлено, seed не добавлен.
- Шумовой запуск (`patches-noise.json`): `'seed': [1337]` → `[1338]` — seed бустера, который автор задал сам.
- `silent` xgboost 3 не использует (предупреждение `Parameters: { "silent" } are not used`); он управлял только
  выводом, правки нет.
