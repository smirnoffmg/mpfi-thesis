# Правки скрипта akshaykurmi/rfgridsearch для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), пути scratch-папки
  сверки. Вывод: вместо меток `clf.predict` поверх `sample_submission.csv` (строк в нём столько, сколько в тесте
  Kaggle) пишется `QuoteNumber` и вероятность класса 1 `clf.predict_proba(X_test)[:, 1]` в `<argv[1]>/RF_grid.csv`
  (отсюда `import sys`): сверка бинарных решений идёт по меткам при доле класса (20.10/5), а не при пороге 0,5.
- Совместимость, логика та же: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал
  pandas 2015 года (иначе `groups.get('object')` пуст и скрипт падает); `sklearn.grid_search` →
  `sklearn.model_selection`, снят `iid=False` (параметр удалён; нынешний GridSearchCV и так усредняет фолды без весов,
  как `iid=False`); `train['PropertyField29'].fillna(0.5, inplace=True)` и три такие же строки →
  `train['PropertyField29'] = train['PropertyField29'].fillna(0.5)`: в pandas 3 (Copy-on-Write) цепочечный `inplace`
  не меняет таблицу, пропуски остались бы, и лес scikit-learn 1.9 принял бы их как NaN.
- Ресурсы: `'n_jobs':[-1]` → `[4]` (на Mac параллельно идут другие сверки); деревья от числа потоков не зависят.
- Seed: автор не задаёт его вовсе (лес берёт глобальный генератор numpy, каждый запуск свой). Запуск seed_a —
  `RandomForestClassifier(verbose=2, random_state=0)` (patches-modern.json), шумовой seed_b — `random_state=1`,
  остальное то же. Фолды `cv=3` без перемешивания, от seed не зависят.
