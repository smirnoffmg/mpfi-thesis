# Правки ноутбука vinaykumars/loan-default-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1,
xgboost 3.4.1).

- Ввод: `/kaggle/input/loan-default-prediction/train_v2.csv.zip` и `test_v2.csv.zip` → обучающая и отложенная части
  общего разбиения (`tools/parts.py`, `train_part.csv` и `test_part.csv`). pandas читает их так же, как у автора
  (ячейка 6): 653 float64, 99 int64, 19 object; f466 (целые за пределом int64) — float64.
- Вывод: `os.chdir(r'/kaggle/working')` (ячейка 66) → `seed_a/` или `seed_b/` рабочей папки; там ячейка 67 пишет
  `SUBMISSION_imp.csv` (лес RFC_imp — переносимая модель). Посылка первого леса `SUBMISSION.csv` пишется рядом, в
  `<seed>_full_SUBMISSION.csv` корня рабочей папки, чтобы в папке запуска был один CSV для `tools/compare.py`.
  Ячейки 68–69 (`FileLink`, только ссылка в интерфейсе Kaggle) пропущены.
- Совместимость, без изменения логики: `.astype(np.bool)` → `.astype(bool)` в ячейке 23 (`np.bool` удалён в
  numpy 1.24).
- Seed: автор задаёт все seed сам (`sample(random_state=2)`, `train_test_split(random_state=42)`, оба
  `RandomForestClassifier(random_state=42)`); запуск автора (`patches.json`) их не меняет. Шумовой запуск
  (`patches-noise.json`): `random_state=42` → 1 у обоих лесов, RFC (ячейка 39, отбор признаков по важности) и
  RFC_imp (ячейка 47); перемешивание и разбиение автора не трогаются, как и в адаптере.
- Логистическая регрессия и XGBoost ячейки 39 и все кросс-валидации запускаются как у автора (это отчёты, на леса
  не влияют); при запуске задано `OMP_NUM_THREADS=4` (только число потоков XGBoost).
