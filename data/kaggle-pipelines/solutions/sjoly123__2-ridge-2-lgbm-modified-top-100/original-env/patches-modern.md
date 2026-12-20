# Правки для запуска оригинала в окружении адаптера (20.10/7)

Сверх правок ввода-вывода (`patches.md`): снят `pyximport` (не используется, Cython в окружении нет); `fillna(..., inplace=True)`
на колонке заменён присваиванием (в pandas 3 при copy-on-write `inplace` на колонке таблицу не меняет); снят параметр
`normalize` у `Ridge` (удалён из scikit-learn, у автора `False` — значение по умолчанию); `early_stopping_rounds`,
`verbose_eval` → callbacks LightGBM 4; `get_dummies(sparse=True).values` → `sparse=False` с `astype(float)` (pandas 3 не
собирает разреженную таблицу из категорий и целой колонки; числа те же).
