# Правки ноутбука python4sp/credit-scoring-end-to-end-auto-submit-g-c для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод (ячейка 5): `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная
  части (`/work/train_part.csv`, `/work/test_part.csv`, обе с колонкой `Unnamed: 0`, как файлы соревнования); вместо
  `sampleEntry.csv` таблица посылки собирается из колонки `Unnamed: 0` отложенной части (`Id`, `Probability`; файла-образца
  на эти строки у нас нет); посылка (ячейка 43) — в `/work/seed_a/` (`patches.json`) или `/work/seed_b/`
  (`patches-noise.json`).
- Пропущены: графики (ячейки 18, 20, 21, 23).
- Совместимость: сняты импорты matplotlib и seaborn (ячейки 1, 27) — в окружении их нет, нужны только графикам.
- Шумовой запуск (`patches-noise.json`): `RandomForestClassifier(random_state=4)` → `random_state=5` (ячейка 31).
  Выборка `train_df.sample(5000, random_state=4)` и разбиение `random_state=10` — seed автора, в обоих запусках
  не меняются, как и в адаптере.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
