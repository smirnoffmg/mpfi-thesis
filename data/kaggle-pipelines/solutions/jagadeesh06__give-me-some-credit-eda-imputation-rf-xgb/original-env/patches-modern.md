# Правки ноутбука jagadeesh06/give-me-some-credit-eda-imputation-rf-xgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2).

- Ввод и вывод: `../input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); вместо `sampleEntry.csv` таблица посылки собирается из колонки
  `Unnamed: 0` отложенной части (у нас нет файла-образца на эти строки); посылка в `/work/out/`.
- Пропущены: графики (30, 33, 65); первый случайный поиск леса без SMOTE и его посылка `submission_RF.csv` (45–53) и
  поиск XGBoost (54–58) — на последнюю посылку `submission_RF_S.csv` (21.10/1) они не влияют: ячейка 61 заново
  обучает тот же объект поиска, а сетка леса связана с ним в ячейке 44, до переопределения `param_grid` в 54. Без
  ячейки 51 не нужна и её строка `df_test.drop('SeriousDlqin2yrs')`: в отложенной части цели нет.
- Совместимость: сняты импорты matplotlib, `matplotlib.cm`, seaborn и xgboost (только графики и пропущенный поиск);
  `fillna(..., inplace=True)` на колонке → присваивание (pandas 3, copy-on-write, иначе пропуски остаются);
  `SMOTE.fit_sample` → `fit_resample` (имя в imbalanced-learn ≥ 0.8).
- Шум: автор не задаёт seed ни поиску, ни лесу (SMOTE у него `random_state=0`), два запуска одного ноутбука уже
  различаются. Третий запуск с `RandomForestClassifier(random_state=0)` и `RandomizedSearchCV(..., random_state=0)`
  сравнён с адаптером на сиде 0.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
