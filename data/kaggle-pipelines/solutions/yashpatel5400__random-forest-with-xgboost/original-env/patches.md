# Правки скрипта yashpatel5400/random-forest-with-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения
  (`/private/tmp/ces-yashpatel5400__random-forest-with-xgboost/work/train_part.csv`, `test_part.csv`, рабочий каталог
  сверки); посылка `result.csv` → `.../work/seed_a/` (шумовой запуск — `seed_b/`).
- Seed (решение 01.11 (a)): у `RandomForestClassifier(n_estimators=25)` автор не задаёт `random_state`; в запуске
  автора добавлен `random_state=0`, в шумовом (`patches-noise.json`) — `random_state=1`. Seed xgboost (`"seed": 1`)
  автор задал сам, он не тронут; бустер в посылку не попадает.
- Совместимость: правок не понадобилось. `reg:linear` и `silent` не тронуты: xgboost 3.4.1 принимает `reg:linear` как
  псевдоним `reg:squarederror` (с предупреждением), `silent` не использует (предупреждение).
- Пропусков нет: скрипт выполняется целиком, включая обучение xgboost и `test_probs`, которые в посылку не идут.
- Потоки: оригинал запускается с `OMP_NUM_THREADS=4` (только xgboost; лес у автора в один поток), адаптер с `CES_N_JOBS=1`.
