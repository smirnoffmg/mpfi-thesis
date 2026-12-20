# Правки ноутбука marcosvafg/iesb-miner-ii-aula-05-random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `/kaggle/input/costa-rican-household-poverty-prediction/train.csv`, `test.csv` → обучающая и отложенная части
  по домохозяйствам (20.10/9), `/work/train_part.csv` и `/work/test_part.csv`.
- Вывод: посылка ячейки 51 → `/work/seed_a/submission.csv` (`patches.json`), `/work/seed_b/submission.csv`
  (`patches-noise.json`).
- Пропущены ячейки 36–42: первый лес `rf` без `idhogar`, его посылка (ячейка 51 перезаписывает тот же файл) и график
  важности признаков (matplotlib). Переносится последняя посылка — лес `rf2` (21.10/1). Лес `rf` на `rf2` не влияет:
  ячейка 46 заново берёт `train` и `test` из `df_all`.
- Совместимость, без изменения логики:
  - `df.append(test)` → `pd.concat([df, test])` (`DataFrame.append` удалён в pandas 2.0);
  - `df_all['col'].fillna(v, inplace=True)` → `df_all['col'] = df_all['col'].fillna(v)` для v2a1, v18q1, SQBmeaned,
    meaneduc, rez_esc (ячейки 27, 28, 33): при copy-on-write pandas 3 цепочка с `inplace` не пишет в `df_all`
    (`ChainedAssignmentError`), и без правки в признаках обучающей части остаётся 17610 пропусков, которые
    scikit-learn 1.9 молча принимает; в pandas автора заполнение работало;
  - `n_jobs=-1` → `n_jobs=4` у `rf2` (результат леса от `n_jobs` не зависит; три агента делят 12 ядер).
- Строковые колонки правки не требуют: замена `'yes'/'no'` и `astype(int)` в pandas 3 проходят на типе `str`.
- Шумовой запуск (`patches-noise.json`): `random_state=42` → `43` у `rf2`, вывод в `seed_b`.
