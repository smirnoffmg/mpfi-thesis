# Правки ноутбука ma12492002/ml-loan-default-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, eli5 0.16.0).

- Ввод и вывод: `train_v2.csv.zip` и `test_v2.csv.zip` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`, `train_part.csv` и `test_part.csv`, по-прежнему `index_col='id'`); `sampleSubmission.csv` для
  отложенной части нет, посылка собирается из её `id` (`pd.DataFrame({'id': test.index, 'loss': 0})`, ячейка 27),
  колонку `loss` ячейка 28 перезаписывает предсказаниями; файл посылки — в `seed_a/` или `seed_b/` рабочей папки.
- Пропущены ячейки, которые только показывают таблицы: 3, 5, 7, 8 (`info()`, число пропусков), 14, 21, 22 (формы
  матриц), 29 (`unique()` посылки).
- Совместимость, без изменения логики: снят вызов `eli5.show_weights` (ячейка 18) — он только рисует таблицу весов
  в ноутбуке, а в eli5 0.16 вне IPython его нет (`AttributeError`); `perm` и отбор признаков не меняются.
- Seed (решение пользователя 01.11 (a)): `RandomForestClassifier` автора без `random_state` (ячейка 25);
  в запуске автора `random_state=0` (`patches.json`), в шумовом `random_state=1` (`patches-noise.json`).
  Разбиение `random_state=42` и `PermutationImportance(random_state=1)` — seed автора, не меняются.
