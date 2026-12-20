# Правки ноутбука elnazalikarami/loan-default-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, eli5 0.16.0).

- Ввод и вывод: `/kaggle/input/.../train_v2.csv.zip` и `test_v2.csv.zip` → обучающая и отложенная части общего
  разбиения (`tools/parts.py`, `train_part.csv` и `test_part.csv`; train по-прежнему без индекса, test с
  `index_col='id'`); `sampleSubmission.csv` для отложенной части нет, посылка собирается из её `id`
  (`pd.DataFrame({'id': test_data.index, 'loss': 0})`, ячейка 29), колонку `loss` ячейка 30 перезаписывает
  предсказаниями; файл посылки — в `seed_a/` или `seed_b/` рабочей папки.
- Пропущены ячейки, которые только показывают таблицы: 2, 4, 5, 6 (`info()`, `head()`, `describe()`), 8, 10
  (таблицы пропусков), 12, 18, 24, 25 (формы), 31 (`unique()` посылки). Ячейка 7 (функция таблицы пропусков)
  оставлена: её вызывает ячейка 11.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn и `sns.set(font_scale = 2)` (ячейка 0,
  только графики; в окружении адаптера этих библиотек нет; `%matplotlib inline` убирает `to_script.py`); снят вызов
  `eli5.show_weights` (ячейка 22) — он только рисует таблицу весов в ноутбуке, а в eli5 0.16 вне IPython его нет;
  `perm` и отбор признаков не меняются.
- Seed (решение пользователя 01.11 (a)): `RandomForestClassifier` автора без `random_state` (ячейка 27);
  в запуске автора `random_state=0` (`patches.json`), в шумовом `random_state=1` (`patches-noise.json`).
  Разбиение `random_state=42` и `PermutationImportance(random_state=1)` — seed автора, не меняются.
