# Правки ноутбука orange90/xgboost-easyensemble-model-and-explanation для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
xgboost 3.4.1).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`, те же колонки с `Unnamed: 0` первой, `index_col=0` автора оставлен);
  посылка в `/work/out/`. В отложенной части нет колонки цели (в `cs-test.csv` она пустая), поэтому в ячейке 66
  `df_test.drop('SeriousDlqin2yrs', axis=1)` → `df_test`. В ячейке 68 `df_test['Unnamed: 0']` → `df_test.index`:
  при `index_col=0` номер строки уже индекс, и колонки с таким именем нет ни в `cs-test.csv`, ни в нашей части —
  строка автора падает с `KeyError` в любой версии pandas; это сборка файла посылки, не модели.
- Пропущены: `info`/`describe` (5, 6); разбиение 80/20 автора и модели 1–4 с их оценками и графиками (15, 17, 20–35,
  39–42) — посылку они не задают: `model_final` в ячейке 65 — новый объект со своим `random_state`; важности и SHAP
  модели 4 (47–59) — только объяснение (`shap.TreeExplainer` на `EasyEnsembleClassifier` к тому же не строится).
  Оставлены 2, 4, 12, 13, 37, 38, 44, 63–70, 72.
- Совместимость: сняты импорты matplotlib и seaborn (только графики; `%matplotlib inline` убирает `tools/to_script.py`);
  `EasyEnsembleClassifier(base_estimator=...)` → `estimator=...` (переименование в imbalanced-learn 0.10, старое имя
  удалено).
- Шумовой запуск: `EasyEnsembleClassifier(n_estimators=50, random_state=42)` → `random_state=43`.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
