# Правки ноутбука nitin007/forest-cover-type-prediction-complete-part-ii для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
matplotlib 3.11.2, seaborn 0.13.2). `patches.json` — запуск автора, `patches-noise.json` — шумовой запуск;
оба полные, пути через заглушку `/work/`. Ни одна ячейка не пропущена: поиск по лесу (ячейки 9–11), лес на всех
строках (12) и кривая обучения (14–15) выполняются, хотя в посылку не идут.

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части; посылка в `/work/out/`.
- Ресурсы (разрешённая правка, на посылку не влияют): `n_jobs=-1` → `4` в `GridSearchCV` (ячейка 10), в лесу
  ячейки 12 и в вызове `plot_learning_curve` (ячейка 15); `nthread=-1` → `4` у XGBoost (ячейка 21).
  Ограничения пулов в ячейке 1: `threadpool_limits(1)` и `parallel_config(backend='loky', inner_max_num_threads=1)`
  (добавлены прежним запуском после `user/real` = 4,7 без них; без `backend` joblib 1.6 падает: «inner_max_num_threads
  ... only supported when backend is not None»). С ними smoke-запуск (3000 строк): `user/real` = 149,03 / 42,73 = 3,5;
  полный запуск автора: 471,75 / 101,34 = 4,65 (четыре процесса loky на поиске по лесу плюс их запуск).
- Совместимость, каждая — после ошибки запуска (логи smoke-запусков на 3003 строках):
  - `import matplotlib.pyplot as plt` → перед ним `matplotlib.use('Agg')`: запуск 3 повис в `plt.show()`
    (ячейка 15) — стек `show (in _macosx...) → -[NSApplication run]`, 0 % CPU; бэкенд macOS ждёт закрытия окна.
  - `from sklearn.grid_search import ...` → `sklearn.model_selection` (запуск 1: «ModuleNotFoundError: No module
    named 'sklearn.grid_search'»).
  - `rfc.grid_scores_` → `rfc.cv_results_` (запуск 2: «AttributeError: 'GridSearchCV' object has no attribute
    'grid_scores_'»); значение ячейки только отображается.
  - `from sklearn.cross_validation import StratifiedKFold` → `sklearn.model_selection` (запуск 4:
    «ModuleNotFoundError: No module named 'sklearn.cross_validation'»).
  - `StratifiedKFold(y_train, n_folds=10, shuffle=True)` → `StratifiedKFold(n_splits=10, shuffle=True)` (запуск 5:
    «TypeError: StratifiedKFold.__init__() got an unexpected keyword argument 'n_folds'»); объект передаётся в
    `RandomizedSearchCV`, который автор не обучает.
  - `early_stopping_rounds=100`, `eval_metric='merror'` переданы модели через `set_params`, а не в `fit`
    (запуск 6: «TypeError: XGBClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'»).
  - Классы 1–7 → 0–6 при обучении (`y - 1`, в том числе в `eval_set`) и обратно после `predict` (`+ 1`)
    (запуск 7: «ValueError: Invalid classes inferred from unique values of `y`. Expected: [0 1 2 3 4 5 6], got
    [1 2 3 4 5 6 7]»); xgboost времени автора кодировал классы сам (`self._le` в `predict` xgboost 0.72).
- Предсказание после ранней остановки — сегодняшнее (решение 05.11 (s): только текущие версии, без имитации
  старого поведения): `XGBC.predict(...)` в ячейках 22 и 23 не меняется, кроме `+ 1` выше, и берёт лучшую
  итерацию (запуск автора: последняя итерация 208, лучшая 108; шумовой: последняя 180, лучшая 80). Прежний
  черновик давал `predict` все деревья (`iteration_range` до `num_boosted_rounds()`), как, по документации
  xgboost 0.72, делал `predict(..., ntree_limit=0)` («use all trees»); эта правка убрана из обоих файлов правок и
  из адаптера. Что ядро автора (январь 2018) шло на xgboost ≤ 0.72 и предсказывало всеми деревьями —
  непроверенное допущение, старый xgboost не запускался.
- Сиды. Разбиение для ранней остановки у автора фиксировано (`random_state=123`) и не меняется. XGBoost у
  автора без `random_state` — сид библиотеки по умолчанию (0) сохранён в запуске автора (05.11 m); шумовой
  запуск: `XGBClassifier(random_state=1, ...)`. Не засеяны и оставлены как есть (05.11 p): `train_test_split`
  ячейки 9 и леса ячеек 10, 12, 15 — их результаты (напечатанная точность, лучшие параметры, график) в
  посылку не идут; два запуска печатают разные лучшие параметры поиска.
