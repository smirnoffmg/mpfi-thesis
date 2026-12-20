# Правки для запуска оригинала в окружении адаптера (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1,
LightGBM 4.7.0), `OMP_NUM_THREADS=4`. Сверх правок ввода-вывода (`patches.md`):

- снят `pyximport` (ничего не компилируется, Cython в окружении нет);
- `fillna(..., inplace=True)` на колонке заменён присваиванием (в pandas 3 при copy-on-write `inplace` на колонке
  таблицу не меняет);
- снят параметр `normalize` у `Ridge` (удалён из scikit-learn, у автора `False` — значение по умолчанию);
- `max_bin=8192` у `lgb.Dataset` → `params={'max_bin': 8192}` (в LightGBM 4 у `Dataset` нет аргумента `max_bin`;
  значение то же);
- `early_stopping_rounds`, `verbose_eval` → callbacks LightGBM 4 (`early_stopping`, `log_evaluation`);
- `get_dummies(sparse=True).values` → `sparse=False` с `astype(float)` (pandas 3 не собирает разреженную таблицу из
  категории и целой колонки; числа те же).
