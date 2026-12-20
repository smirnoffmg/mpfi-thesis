# Правки ноутбука funxexcel/santander-xgb-pipeline-auc-0-80 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`). Разбиение автора 70/30 (`random_state=0`, ячейка 12) не тронуто.
- Вывод: посылка `Santander_XGB_Better_Pipe.csv` пишется в `/work/out/`.
- Ячейки не пропускались; правок совместимости не понадобилось.
- Потоки: `n_jobs = -1` у `RandomizedSearchCV` → 2 (общий Mac); на результат не влияет.
- Seed (решение 01.11 a): автор не задаёт seed случайному поиску; в запуске автора добавлен `random_state = 0`.
  XGBoost у автора без seed — библиотечный по умолчанию 0, не тронут.
- Шумовой запуск: `RandomizedSearchCV(..., random_state = 1)` и `XGBClassifier()` → `XGBClassifier(random_state=1)`.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
