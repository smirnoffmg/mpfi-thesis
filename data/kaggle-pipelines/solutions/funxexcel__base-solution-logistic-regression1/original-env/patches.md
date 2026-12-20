# Правки ноутбука funxexcel/base-solution-logistic-regression1 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Ячейки не пропускаются.

- Ввод и вывод: `../input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); вместо `sampleEntry.csv` (нужен только для показа в ячейках 8 и 43)
  таблица собирается из колонки `Unnamed: 0` отложенной части; посылка в `/work/out/submission_file.csv`.
- Формат ввода: в `cs-test.csv` Kaggle колонка `SeriousDlqin2yrs` есть, но пуста, а в нашей отложенной части её нет;
  ячейка 19 (`y_test = test['SeriousDlqin2yrs']`, `test.drop([... 'SeriousDlqin2yrs'])`) падает:
  `KeyError: 'SeriousDlqin2yrs'` (smoke-прогон, `y_test = test['SeriousDlqin2yrs']`, строка 54 скрипта). После чтения
  в отложенную часть вставлена пустая колонка на её место в файле Kaggle (второй колонкой, `np.nan`); `y_test` нигде
  дальше не используется. Правка 02.11 (e) в оригинале; адаптеру она не нужна — он сам отбрасывает цель.
- Потоки: `cross_val_score(..., n_jobs=-1)` → `n_jobs=4` (общие 12 ядер); на посылку не влияет. user/real smoke-прогона
  2,1, вложенные пулы не протекают.
- Шумовой запуск (`patches-noise.json`): `LogisticRegression(random_state=42)` → 43. Решатель lbfgs случайных чисел не
  берёт, предсказания совпадают побитово. `StratifiedKFold(random_state=1)` автора не меняется: от него зависит только
  печатаемый ROC AUC кросс-валидации.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
