# Правки скрипта edguy99/have-a-look-at-the-tree для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Правок совместимости не понадобилось: скрипт прошёл без изменений логики.

- Ввод: `../input/training.csv` → `/work/training.csv`, `../input/test.csv` → `/work/test_part.csv`
  (отложенная часть общего разбиения, 20.10/2).
- `/work/training.csv` собирает `build_training.py` из `train_part.csv` (`tools/parts.py`): в таблице соревнования
  нет трёх колонок, которых нет в тесте Kaggle (`production`, `mass`, `min_ANNmuon`, 12.10/12), а строка 13 берёт
  признаки по позиции, `training.columns[1:-5]`. Колонки возвращены по `id` из `training.csv` Kaggle для строк
  обучающей части и поставлены в порядок колонок Kaggle; модель их не использует (срез отбрасывает их вместе с
  `id`, `SPDhits` и `signal`). Напечатанный список признаков — 45 колонок от `LifeTime` до `p2_eta`, как у автора.
- Вывод: `rf_submission.csv` → `/work/seed_a/rf_submission.csv` (`patches.json`, seed автора `random_state=1`).
- Шумовой запуск (`patches-noise.json`): те же правки, вывод в `/work/seed_b/`, `random_state=1` → `2`.
- `n_jobs` не менялся: лес из 15 деревьев идёт в одном потоке около 5 с.

Порядок: `build_training.py WORKDIR` после `tools/parts.py`, затем `tools/to_script.py` с каждым файлом правок.
