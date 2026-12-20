# Правки ноутбука msahamed/safe-driver-prediction-top-1-lightgbm-0-29132 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1 — только ради импорта в ячейке 0).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`, `na_values=-1` как у автора); посылка → `/work/out/lightgbm_submit_ensemble_features.csv`
  (формат `%.6f` оставлен).
- Пропущены ячейки 1 (настройки matplotlib, `get_ipython`), 10 и 35 (тепловые карты seaborn), 17 (график пропусков);
  снят импорт `matplotlib.pyplot` в ячейке 0. На посылку они не влияют.
- Ограничение потоков: в оба набора параметров LightGBM добавлено `n_jobs = 4` (`lgb_params['n_jobs'] = 4`,
  `lgb_params2['n_jobs'] = 4`): машину делят три агента; адаптер тоже обучает в 4 потока.
- Совместимость (ячейка 19): `df_train[feature].fillna(df_train[feature].mode()[0],inplace=True)` →
  `df_train[feature] = df_train[feature].fillna(...)`, так же для `df_test`. В pandas 3 действует только Copy-on-Write,
  и inplace-метод на выбранной колонке не меняет таблицу («Updating a column selected from a DataFrame with an
  inplace method will also not work anymore», руководство по миграции pandas; в 2.1 о том же предупреждение,
  а `warnings.filterwarnings('ignore')` автора его глушит). Без правки пропуски оставались незаполненными
  (ячейка 23 насчитала у `ps_car_03_cat` три значения вместе с NaN), и первый прогон E71 разошёлся с адаптером на
  0,0131 при пороге 0,0079. В pandas автора (2017) этот приём заполнял колонку, как и задумано ячейками 18–21
  (их проверка пропусков). Логика не меняется.
- Шумовой запуск (`patches-noise.json`): `lgb_params['random_state']` и `lgb_params2['random_state']` = 7 вместо
  `random_state` (6). Сид фолдов `StratifiedKFold` и `np.random.seed` остаются 6: автор зафиксировал фолды, как
  в принятом eikedehling (сид фолдов 2016); адаптер тоже держит фолды на 6 и меняет только сид бустеров.
