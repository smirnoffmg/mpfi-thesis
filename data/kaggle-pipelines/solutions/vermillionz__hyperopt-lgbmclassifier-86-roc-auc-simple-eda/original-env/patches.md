# Правки ноутбука vermillionz/hyperopt-lgbmclassifier-86-roc-auc-simple-eda для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
hyperopt 0.3.0, imbalanced-learn 0.14.2, yellowbrick 1.5). `patches.json` — запуск с seed автора,
`patches-noise.json` — шумовой запуск; оба полные, `/work/` при запуске на Mac подставляется путём рабочей папки.

## Ввод и вывод

- `../input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части (`/work/train_part.csv`,
  `/work/test_part.csv`); посылка `submission.csv` → `/work/out/submission.csv` с `float_format='%.17g'`.

## Пропущенные ячейки (только графики, в посылку ничего не идёт)

- 6, 12, 13, 21, 23, 24, 25 (графики разведки), 30 (`plot_roc`, нужна только графикам), 38 (график важности
  признаков леса), 40, 44, 50 (ROC-кривые). Вместе с ними снят импорт seaborn и `matplotlib.pyplot`.
- Не после ошибки, только вывод: `matplotlib.use('Agg')` в первой ячейке — yellowbrick рисует в `fit` и `show`
  ячейки 42 (оставлены), без окна на Mac.
- Все вычисления оставлены: SMOTE (33–34), лес (37, 39), RFECV на LightGBM (41–43), поиск hyperopt (46–47), итоговая
  модель (48–49), посылка (51).

## Потоки (не ошибки; разрешённая правка совместимости, по 12 ядрам на трёх агентов)

- `RandomForestClassifier(n_jobs=4)` (ячейка 37), `LGBMClassifier(..., n_jobs=4)` для RFECV (41), в цели поиска
  `LGBMClassifier(**params, n_jobs=1)` и `cross_val_score(..., n_jobs=4)` вместо `-1` (46), итоговая модель
  `n_jobs=4` (48). У автора — все ядра. Те же числа потоков в адаптере (`CES_N_JOBS=4`).
- user/real: дымовой запуск 0,85, 20 тыс. строк 1,23, полные запуски 1,91 и 1,83 — вложенных пулов нет;
  threadpoolctl не нужен. sys больше user только в дымовом запуске на 3 880 строках (96 с против 89 с: OpenMP
  LightGBM на четырёх потоках на крошечных данных), в полных запусках sys 79–82 с при user 518–521 с.

## Совместимость, каждая после ошибки в запуске оригинала (дымовой запуск, 5 000 строк обучающей части)

1. `df_train.append(df_test)` → `pd.concat([df_train, df_test])` (ячейка 10). Ошибка:
   `AttributeError: 'DataFrame' object has no attribute 'append'` (pandas ≥ 2.0).
2. `df_append['AgeGroup'].replace(mask_2,inplace=True)` → `df_append['AgeGroup'] = df_append['AgeGroup'].cat.rename_categories(mask_2)`
   (ячейка 15). Ошибка: `TypeError: Cannot setitem on a Categorical with a new category (0), set the categories first`.
   pandas 3 не меняет категории через `replace`, а цепочечный `inplace` при copy-on-write ничего не делает.
   Старый pandas (1.x, не проверено) переименовывал категории — та же категориальная колонка с категориями 0, 1, 2.
3. `df_train['AgeGroup'].fillna(df_train['AgeGroup'].median(),inplace=True)` →
   `df_train['AgeGroup'] = df_train['AgeGroup'].fillna(df_train['AgeGroup'].astype(float).median())` (ячейка 27).
   Ошибка: `TypeError: 'Categorical' with dtype category does not support operation 'median'`. Минимальная починка
   по 05.11 (t): медиана кодов как чисел, заполнение присваиванием (copy-on-write); намерение — markdown ячейки 26
   («fill it in with values of our median»). Падал ли так же pandas автора, не проверено (выводов в ноутбуке нет).
   На нашей обучающей части заполняется одна строка (возраст меньше 20).
4. Окружение, не код: `setuptools==84.2.1` в requirements.txt. Ошибка в ячейке 29:
   `ModuleNotFoundError: No module named 'distutils'` (yellowbrick 1.5, `style/rcmod.py`, `from distutils.version import LooseVersion`;
   в Python 3.12 distutils нет).
5. `smote.fit_sample(X_train,y_train)` → `smote.fit_resample(X_train,y_train)` (ячейка 33). Ошибка:
   `AttributeError: 'SMOTE' object has no attribute 'fit_sample'. Did you mean: 'fit_resample'?`
6. 02.11 (e): `df_train = df_append[0:146076]` / `df_test = df_append[146076:]` → граница `n_train = len(df_train)`
   (ячейка 19). 146 076 — число строк полного train Kaggle с известным NumberOfDependents (150 000 − 3 924, проверено);
   наша обучающая часть после ячейки 8 — 77 891 строка, вся таблица ячейки 10 — 97 891 строка, меньше 146 076.
   Как написано, вся отложенная часть уходит в обучение с пустой целью, а `df_test` пуст: запуск печатает
   `Train Shapes (19880, 10)` (из 3 880 строк с целью) и падает на SMOTE: `ValueError: Input y contains NaN.`
7. 20.10/7, copy-on-write: `df_append['MonthlyIncome'].fillna(...,inplace=True)` и то же для NumberOfDependents →
   присваивание (ячейка 17). Ошибка: `ValueError: Input X contains NaN.` в SMOTE (пропуски MonthlyIncome остались).
   После правки матрицы признаков оригинала и адаптера (X_train 62 312 × 10 и отложенная часть 20 000 × 10)
   совпадают побитово, пропусков MonthlyIncome нет.
8. `fmin(..., rstate=np.random.RandomState(1), ...)` → `rstate=np.random.default_rng(1)` (ячейка 47). Ошибка:
   `AttributeError: 'numpy.random.mtrand.RandomState' object has no attribute 'integers'` (hyperopt ≥ 0.2.7 берёт
   Generator). Поток случайных чисел поиска другой, чем у автора: какие настройки нашёл он, не проверено.

## Шумовой запуск (patches-noise.json)

- Поиск `default_rng(2)` вместо 1, итоговая модель `random_state=1` вместо 0, модели кросс-валидации с
  подсидами LightGBM по умолчанию + 1 (`data_random_seed=2, feature_fraction_seed=3, bagging_seed=4, drop_seed=5,
  objective_seed=6, extra_seed=7`) — как seed 1 адаптера.

## Без seed (05.11 p)

- Лес ячейки 37 и LightGBM внутри RFECV (41–42) автор не задаёт seed; их выход идёт только в печать и графики
  (AUC леса на 20 % автора: 0,83613 в запуске seed_a и 0,83953 в seed_b), в посылку не попадает — оставлены без seed.
  SMOTE с `random_state=0` автора не тронут; его выход не используется (ячейка 35).
