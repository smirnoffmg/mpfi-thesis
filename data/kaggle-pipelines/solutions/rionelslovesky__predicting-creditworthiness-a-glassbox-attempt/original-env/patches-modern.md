# Правки ноутбука rionelslovesky/predicting-creditworthiness-a-glassbox-attempt для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv` (ячейки 2 и 34) → обучающая часть
  (`/work/train_part.csv`), `cs-test.csv` (ячейки 4 и 55) → отложенная часть (`/work/test_part.csv`); посылка в
  `/work/out/submission.csv`.
- Пропущена ячейка 9 (`test_data.drop(['SeriousDlqin2yrs'])`): в отложенной части колонки цели нет, а в `cs-test.csv`
  она была пустой.
- Seed (решение 01.11 (a)): автор не задаёт seed ни лесу, ни бустингу, ни случайному поиску. В запуске автора
  `RandomForestRegressor(random_state=0)`, `GradientBoostingRegressor(random_state=0)`,
  `RandomizedSearchCV(..., random_state=0)`; в шумовом запуске все три — `random_state=1`. Seed разбиения автора
  (`random_state=1`, ячейка 21) не меняется.
- Правок совместимости не понадобилось.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
