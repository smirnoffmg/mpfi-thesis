# Правки для запуска оригинала в окружении адаптера (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1,
LightGBM 4.7.0), `OMP_NUM_THREADS=4`. Сверх правок ввода-вывода (`patches.md`):

- `fillna(..., inplace=True)` на колонке заменён присваиванием (в pandas 3 при copy-on-write `inplace` на колонке
  таблицу не меняет);
- `get_dummies(sparse=True).values` → `sparse=False` с `astype(float)` (pandas 3 не собирает разреженную таблицу из
  категории и целой колонки; числа те же);
- снят `verbose_eval=100` у `lgb.train` (удалён в LightGBM 4; наборов для оценки у автора нет, печатать нечего).
