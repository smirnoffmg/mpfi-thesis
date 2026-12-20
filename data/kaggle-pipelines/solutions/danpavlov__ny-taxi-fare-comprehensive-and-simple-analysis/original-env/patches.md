# Правки ноутбука danpavlov/ny-taxi-fare-comprehensive-and-simple-analysis для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, geopy 2.5.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; отличаются только seed разбиения
и папкой посылки.

- Ввод: `../input/train.csv` (`nrows=100000`, типы автора сохранены) и `../input/test.csv` → обучающая и отложенная
  части общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`); в обучающей части 80 000 строк, `nrows`
  её не режет.
- Вывод: посылка XGBoost (ячейка 67) → `/work/seed_a/XGBSubmission.csv` (шумовой запуск — `/work/seed_b/`).
- Пропущены ячейки 5 (список `../input`), 16, 17, 40 (графики) и 53–56 (посылка линейной регрессии). Ячейка 66
  выбирает посылку XGBoost, она и переносится (21.10/1). Посылка линейной регрессии на нашей отложенной части падает:
  в одной строке нет координат высадки, `LinearRegression` не принимает NaN (02.11/e); в тесте Kaggle таких строк
  нет. XGBoost пропуски принимает, адаптер линейную регрессию не переносит, поэтому правка в адаптер не нужна.
  Обучение линейной регрессии и её оценки (ячейки 51–52) оставлены, на посылку XGBoost они не влияют.
- Совместимость: сняты импорты matplotlib и seaborn (`%matplotlib inline` снимает `to_script.py`);
  `'objective':'reg:linear'` → `'reg:squarederror'` (то же имя в xgboost 2+); `ntree_limit = xgbm.best_ntree_limit`
  → `iteration_range = (0, xgbm.best_iteration + 1)` (`ntree_limit` убран в xgboost 2; при одном дереве на раунд
  это те же деревья).
- Seed (01.11/a): разбиение для ранней остановки (ячейка 46) у автора без seed; запуск автора —
  `random_state=0`, шумовой — `random_state=1`. Сам xgboost без подвыборок детерминирован, seed бустинга не задан,
  как у автора. Адаптер тянет это разбиение с seed модели.
