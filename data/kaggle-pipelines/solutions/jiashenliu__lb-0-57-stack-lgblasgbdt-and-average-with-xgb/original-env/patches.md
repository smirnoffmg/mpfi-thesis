# Правки скрипта jiashenliu/lb-0-57-stack-lgblasgbdt-and-average-with-xgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0), из папки прогона (`seed_a/`, `seed_b/`), рядом с которой лежат части `tools/parts.py`.

- Ввод: `../input/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv` (обучающая и отложенная части
  общего разбиения); `ls ../input` → `ls ..`. Вывод — файл автора `subXgb_Stack_Stack_No_ID.csv` в папке прогона,
  без изменений.
- Совместимость, без изменения логики: `DataFrame.append` (удалён в pandas 2) подменён тем же склеиванием строк
  через `pd.concat`; `dtype == 'object'` дополнено строковым типом pandas 3 (иначе текстовые колонки не кодируются
  и TruncatedSVD падает на строках).
- Seed (решение пользователя 01.11 (a)): у `GradientBoostingRegressor` (l. 237) seed нет, а `max_features=0.95`
  выбирает признаки случайно; в прогоне автора `random_state=0`, в шумовом — 1 (`patches.json`,
  `patches-noise.json`).
- Шумовой запуск (`patches-noise.json`): те же правки и seed автора +1 — 420 → 421 (пять разложений и
  `sample`), 42 → 43 (`bagging_seed`, `feature_fraction_seed` LightGBM, `seed` одиночного XGBoost), бустинг
  sklearn 0 → 1. Это соответствует seed модели 1 адаптера. `Lasso(random_state=42)` не тронут: при циклическом
  обходе seed ни на что не влияет.
- Значения из пробинга лидерборда (l. 337–371) оставлены: ни один их ID не встречается в train соревнования,
  на отложенной части они ничего не меняют.
