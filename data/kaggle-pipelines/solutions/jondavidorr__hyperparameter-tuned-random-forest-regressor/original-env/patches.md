# Правки ноутбука jondavidorr/hyperparameter-tuned-random-forest-regressor для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Два файла правок,
каждый полный: `patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (seed 1);
различаются только двумя seed из раздела «Seed». Пути — заглушка `/work/`.

- Ввод: `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения, `tools/parts.py`). Ячейки 46 и 59 читают `sample_submission.csv` с диска
  автора (`C:/Users/jonda/...`) → `/work/sample_submission.csv`; файл строит `make_sample_submission.py <dir>`
  (колонка `ID` из `test_part.csv` и `target` 0, форма Kaggle-файла `ID,target`). Посылки ячеек 46 и 59
  нужны только для запуска оригинала, в посылку ячейки 69 не идут.
- Вывод: посылки ячеек 46 и 59 → `/work/out/other/`, последняя посылка (ячейка 69) → `/work/out/RF_<cv>_.csv`.
  Каталоги `out/other` создаются перед запуском.
- Пропущены ячейки только с графиками, ничего не дающие посылке: 24 (стиль seaborn), 25, 27 (гистограммы цели;
  в 27 ещё `normed=1`, которого нет в нынешнем matplotlib), 37, 40, 63. С ними сняты импорты matplotlib и
  seaborn (ячейка 2). Остальные ячейки, включая лес по умолчанию (45), разбиение и два леса ячейки 56 и лес
  ячейки 59, выполняются.
- Потоки: `RandomForestRegressor()` ячейки 45 и `base_model` ячейки 56 получили `n_jobs=4` (разрешённая правка,
  только скорость; обучение леса от n_jobs не зависит). Лес ячейки 69 оставлен с `n_jobs=1` автора.
  user/real на полных прогонах 3,3 (269,8 / 81,4 с) и 3,3 (281,9 / 85,0 с), вложенных пулов нет.
- Совместимость (20.10/7), каждая после ошибки прогона оригинала на срезе 1000 строк:
  - `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (ячейка 50).
    Ошибка: `run1.log`: `ModuleNotFoundError: No module named 'sklearn.cross_validation'`.
  - `min_impurity_split=None` снят в лесах ячеек 56, 59 и 69 (параметр удалён из scikit-learn).
    Ошибка: `run2.log`: `TypeError: RandomForestRegressor.__init__() got an unexpected keyword argument 'min_impurity_split'`.
  - `criterion='mse'` → `'squared_error'` там же (переименование). Ошибка: `run3.log`:
    `InvalidParameterError: The 'criterion' parameter of RandomForestRegressor must be a str among {'absolute_error', 'squared_error', 'poisson'}. Got 'mse' instead.`
- Seed (01.11 a): в ячейке 69 `KFold(n_splits=10, shuffle=True)` и лес в `runRF` (`random_state=None`) без seed —
  оба получают `random_state=0` в запуске автора и `random_state=1` в шумовом (в адаптере — seed модели).
- Без seed оставлены (05.11 p) случайные шаги, которые в посылку ячейки 69 не попадают: лес ячейки 45,
  `train_test_split` ячейки 52, `best_random` ячейки 56 (печатает RMSE), лес ячейки 59. Их вычисления сохранены.
- `inplace=True` в ноутбуке нет; перебор множества (ячейка 17) только печатается.
