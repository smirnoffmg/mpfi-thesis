# Правки для запуска оригинала в окружении адаптера (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Сверх правок ввода-вывода (`patches.md`):

- `from sklearn.externals import joblib` → `import joblib` (модуль удалён из scikit-learn; joblib в скрипте не используется);
- `pd.concat([df_train, df_test], 0)` → `axis=0` (в pandas 3 ось только именованным аргументом);
- `fillna(..., inplace=True)` на колонке заменён присваиванием (в pandas 3 при copy-on-write `inplace` на колонке
  таблицу не меняет);
- `get_dummies(sparse=True).values` → `sparse=False` с `astype(float)` (pandas 3 не собирает разреженную таблицу из
  категорий и целой колонки; числа те же);
- `lgb.Dataset(..., max_bin=...)` → `params={'max_bin': ...}` (в LightGBM 4 у `Dataset` нет аргумента `max_bin`);
- `early_stopping_rounds=50, verbose_eval=0` → `callbacks=[lgb.early_stopping(50, verbose=False)]` (LightGBM 4).
  Обучающая выборка в `valid_sets` для остановки не используется.
