# Правки ноутбука titericz/giba-countvectorizer-d-lb-1-43 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск автора (seed 0, посылка в `/work/seed_a/`), `patches-noise.json` — шумовой запуск
(seed 1, `/work/seed_b/`); в остальном файлы одинаковы.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения, 20.10/2). Вывод: `giba-rf-1.csv` → `/work/seed_a/` или `/work/seed_b/`.
- Размер обучающей части: автор режет матрицу по `4459` — числу строк train Kaggle (ячейки 5, 6); здесь по `len(y)`,
  числу строк обучающей части. Та же правка в адаптере (02.11 e).
- Совместимость: `train.append(test)` → `pd.concat([train, test], sort=True)` (в pandas 2 `append` удалён).
  `sort=True` повторяет поведение pandas 0.23: столбцы test идут в другом порядке (`target` дописан в конец), и
  pandas 0.23 при невыровненной оси сортировал её (release notes v0.23.0, «Concatenation will no longer sort»).
  Версия pandas в образе автора не записана — то, что у автора столбцы были отсортированы, не проверено запуском.
  `criterion='mse'` → `'squared_error'` (scikit-learn 1.2 убрал `mse`), `np.int` → `int` (numpy 1.24 убрал `np.int`).
  `n_jobs=-1` → `n_jobs=4` (предсказания леса от числа потоков не зависят; три агента делят 12 ядер).
- Seed (01.11 a): автор не задаёт seed лесу; `random_state=0` в запуске автора, `random_state=1` в шумовом.
