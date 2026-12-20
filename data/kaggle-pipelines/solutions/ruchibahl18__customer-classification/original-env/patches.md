# Правки ноутбука ruchibahl18/customer-classification для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2).

- Ввод и вывод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка `RandomForect.csv` → `/work/out/`.
- Пропущены: логистическая регрессия и дерево решений (ячейки 42–43, 52, 54) — их модели ни в одну посылку не идут,
  печатают только точность; лес (56) и посылка (60–61) от них не зависят.
- Совместимость: сняты импорты seaborn и matplotlib (графиков в ноутбуке нет); `new_train_df[col].fillna(..., inplace
  =True)` → присваивание (pandas 3, copy-on-write: иначе пропуски остаются и SMOTE падает); `SMOTE(kind="regular")` →
  `SMOTE()` (параметр `kind` удалён в imbalanced-learn 0.6, «regular» — обычный SMOTE); `fit_sample` → `fit_resample`
  (имя в imbalanced-learn ≥ 0.8); `n_jobs=-1` у леса → 4 (общий Mac; на деревья не влияет).
- Seed (01.11/a): автор не задаёт seed ни модулю `random` (значения заполнения пропусков, ячейка 34), ни SMOTE, ни лесу.
  Запуск автора (`patches.json`): `random.seed(0)` перед циклом заполнения, `SMOTE(random_state=0)`,
  `RandomForestClassifier(..., random_state=0)`; шумовой запуск (`patches-noise.json`): те же места с 1.
  Разбиение автора `train_test_split(..., random_state=99)` не тронуто.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
