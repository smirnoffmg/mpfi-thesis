# Правки ноутбука chandrimad31/insurance-loss-severity-in-depth-model-analysis для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
statsmodels 0.15.0). Два файла правок: `patches.json` (прогон автора, seed 12345) и `patches-noise.json`
(шумовой прогон); они отличаются одной строкой ячейки 114.

- Ввод и вывод: `../input/allstate-claims-severity/train.csv`, `test.csv` → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения); `sample_submission.csv` (нужен только
  ради колонки `id`) → `pd.DataFrame({'id': test_data['id'], 'loss': 0.0})` из отложенной части; посылка
  `AllstateClaimsPred.csv` → `/work/out/`.
- Пропущены ячейки, которые только рисуют или показывают и ничего не дают посылке: 10 (`!pip install dabl`),
  11 (`%%javascript`), 12 (графики dabl), 14, 29, 31, 33, 40, 49, 53, 54, 61–64 (графики, QQ-графики; в 61 —
  `np.random.normal` только для графика), 84, 85, 87, 89, 91 (визуализаторы yellowbrick: рисуют остатки и ошибку
  предсказания; `fit` внутри них переобучает `ridge`, `lasso`, `enet` на тех же `X_train`, что и ячейка 82, и
  ещё `Lasso(alpha=0.1)` только для картинки; yellowbrick не ставится), 99, 108, 109, 111, 112, 116, 117, 121, 122
  (графики глубин листьев). Вместе с ними не нужны matplotlib, seaborn, plotly.
- В ячейках, где вычисление и график смешаны, оставлено вычисление, сняты строки графика: 22 (перемешивание и
  PCA на 2 компоненты оставлены, scatter снят), 24 (PCA на 3 компоненты оставлен, `px.scatter_3d` снят),
  55 и 56 (колонки `log_loss` и `log_loss_+_100` оставлены — от второй зависит `train_data.columns[-2]` ячейки 66;
  `sns.distplot` снят), 73, 74, 77, 79 (циклы обучения и кросс-валидации по 200 alpha и печать времени
  оставлены, график снят), 82 (обучение четырёх моделей оставлено, график коэффициентов снят).
- Потоки: `n_jobs=-1` → `n_jobs=4` в ячейках 20, 45, 68, 94, 96, 101, 102, 114, 115, 119, 120 (лес-классификатор,
  `LinearRegression`, `cross_val_score` ячейки 68, все `RandomForestRegressor`); вложенной утечки нет —
  user/real дымового прогона 268/102 с = 2,6, полных 607,7/238,8 и 557,0/214,9.
- Совместимость, каждая правка после ошибки прогона:
  - ячейка 43: `np.object` → `object` — `AttributeError: module 'numpy' has no attribute 'object'` (numpy 2,
    дымовой прогон, `run.py` строка 171: `list_columns = get_col(df=train_data, type_descr=[np.object, np.number])`);
  - ячейка 47: `display(feature_importance)` → `print(feature_importance)` — `NameError: name 'display' is not
    defined` (`display` есть только в IPython; `run.py` строка 190);
  - ячейки 68 и 72: из `from sklearn.metrics import mean_absolute_error, make_scorer, SCORERS` снят `SCORERS` —
    `ImportError: cannot import name 'SCORERS' from 'sklearn.metrics'` (`run.py` строка 227; убран в
    scikit-learn 1.3, в коде не используется; в ячейке 72 тот же импорт, он упал бы так же).
- Тихих изменений поведения не найдено: `inplace=True` на выбранной колонке в ноутбуке нет; в ячейке 35
  `select_dtypes(include=['object'])` в pandas 3 по-прежнему выбирает str-колонки (с предупреждением).
- Случайные шаги без seed, которые не доходят до посылки (05.11 p), оставлены без seed и выполняются:
  `np.random.permutation` (ячейки 18 и 22), `RandomForestClassifier` состязательной проверки (ячейка 20),
  лес важностей признаков (ячейка 45, его топ-30 автор вписал в ячейку 66 руками).
- Шумовой прогон (`patches-noise.json`): в ячейке 114 у `model_1n_md` (модель посылки) `random_state=seed` →
  `random_state=1`; разбиение ячейки 66 и остальные модели остаются на `seed = 12345`.
