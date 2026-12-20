# Правки ноутбука anktplwl91/introduction-to-model-stacking для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, CatBoost 1.2.10).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части по домохозяйствам (20.10/9);
  `os.listdir("../input")` → `/work`. Посылка: `sample_submission.csv` (Id теста Kaggle) заменён таблицей Id
  отложенной части в порядке `test_part.csv`; файл — `/work/out/Stack_1.csv`. При запуске `/work` подставляется
  каталогом сверки, `/work/out` — каталогом `seed_a` или `seed_b`.
- Пропущены ячейки 4, 5, 8, 11, 13, 16 (описание и графики), 26 (t-SNE только для графиков), 36–38 (графики
  предсказаний); из ячейки 17 сняты строки графика (`del(object_cols[0])` оставлен), из ячейки 42 — `countplot`.
  Ячейки 28–34 оставлены: в них создаются модели, которые ячейки 40–41 обучают заново.
- Наша отложенная часть (01.11 e): ячейка 25 режет one-hot массив на 9557 строк train Kaggle;
  `onehot_arr[:9557, :]` → `[:len(train_df), :]`, `[9557:, :]` → `[len(train_df):, :]`. Та же правка в адаптере.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn; `pd.set_option('future.infer_string', False)`
  — строки как `object`, как их читал pandas 2018 года (иначе ячейки 10 и 18 не видят текстовых колонок);
  `OneHotEncoder(sparse=False)` → `sparse_output=False`; `train_df.append(test_df)` → `pd.concat`;
  `compute_class_weight` с именованными `classes=`, `y=`; `RidgeClassifier(normalize=True)` удалён в
  scikit-learn 1.2 — заменён классом `_NormalizedRidge`, который делает то же, что `_preprocess_data`
  scikit-learn 0.20: центрирование по взвешенному классовыми весами среднему, деление каждой колонки на её
  L2-норму после центрирования (нулевые нормы — 1), затем `RidgeClassifier(class_weight='balanced')`.
  AdaBoost в новой версии работает только по SAMME (у автора по умолчанию SAMME.R) — дрейф версии, как в адаптере.
- Seed (01.11 a): автор не задаёт seed; случайный лес, AdaBoost и MLP получили `random_state=0`, CatBoost —
  `random_seed=0` (его собственное значение по умолчанию). Шумовой запуск: все четыре — 1.
