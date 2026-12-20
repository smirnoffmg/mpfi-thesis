# Правки для запуска оригинала в окружении адаптера (20.10/7)

Сверх правок ввода-вывода (`patches.md`): `sklearn.cross_validation.StratifiedKFold(y, n_folds, shuffle=False,
random_state=42)` → `model_selection.StratifiedKFold(n_splits, shuffle=False).split(...)` (`random_state` при
`shuffle=False` ни на что не влиял, новая версия его запрещает); сняты `silent=True` у `DMatrix` и `params["silent"]`
(удалены из xgboost).
