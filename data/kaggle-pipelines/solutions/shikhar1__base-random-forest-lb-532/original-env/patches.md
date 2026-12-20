# Правки ноутбука shikhar1/base-random-forest-lb-532 для E71 (20.10/7, 01.11 a)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.tsv`, `test.tsv` (разделитель `\t`) → обучающая и отложенная части общего разбиения в CSV
  (`/work/train_part.csv`, `/work/test_part.csv`, их пишет `tools/parts.py`); в отложенной части колонка `train_id`
  переименована в `test_id` при чтении, как в тестовом файле соревнования.
- Вывод: посылка `./rf_v3.csv` → `/work/out/rf_v3.csv`.
- Пропущены ячейки только с показом и счётом (7–11, 16–21, 27, 29, 38–39, 43–44, 47, 56) и ячейка 22 (создаёт пустую
  папку `data/tmp`, которой пользуются только закомментированные кэши feather).
- Совместимость: снят импорт `from IPython.display import display` (IPython в окружении нет, запуск падал с
  `ModuleNotFoundError`; `display` нужен только пропущенным ячейкам показа).
- Потоки: у `RandomForestRegressor` `n_jobs=-1` → `n_jobs=4` (на результат леса с заданным seed не влияет).
- Seed (01.11 a): лес у автора без seed; в запуске автора `random_state=0` (`patches.json`), в шумовом `random_state=1`
  (`patches-noise.json`), больше ничего.
