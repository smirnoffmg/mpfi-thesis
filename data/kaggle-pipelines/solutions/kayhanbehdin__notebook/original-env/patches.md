# Правки ноутбука kayhanbehdin/notebook для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `train.csv.zip`, `test.csv.zip` → обучающая и отложенная части общего разбиения; `sample_submission.csv.zip` →
  `Id` отложенной части (`test_part.csv`) с колонкой `Response`. Вывод — `submission.csv` в каталог из первого аргумента
  скрипта (`OUT = sys.argv[1]`).
- Пропущены ячейки 8–10 (логистическая регрессия, дерево и XGBoost без подбора, только печать оценок): посылка их не
  использует. Ячейки 12, 14, 16 оставлены (в них берётся `best_estimator_`), ячейка 18 — тоже: в ней модели переобучаются
  на вложенных 75 %, из которых строится посылка.
- Совместимость, без изменения логики:
  - сняты импорты matplotlib, seaborn, mlxtend, missingno, shap, lime и `shap.initjs()`, строка `sns.countplot` (графики,
    ни одна из библиотек в модели не участвует); `import xgboost as xgb` и `from sklearn.tree import DecisionTreeClassifier` перенесены в ячейку 0 (они были в пропущенных ячейках 10 и 9);
  - `dropna(thresh=..., how='all', ...)` → без `how`: pandas 2+ не принимает оба аргумента, старый pandas при заданном
    `thresh` игнорировал `how`;
  - `LogisticRegression` в сеточном поиске ячейки 11 → `LiblinearOvR`: scikit-learn 1.8+ не обучает liblinear на 8 классах,
    старый обучал one-vs-rest; обёртка обучает те же OvR-модели через `OneVsRestClassifier` и нормирует вероятности, как
    старый `LogisticRegression`;
  - `xgb.XGBClassifier` в сеточном поиске ячейки 15 → `LabelEncodedXGB`: xgboost 2+ убрал `use_label_encoder=True` и требует
    метки 0..7; обёртка кодирует классы и декодирует предсказания, как делал этот параметр;
  - `submission['Response'][:] = Y_PRED` → `submission['Response'] = Y_PRED`: в pandas 3 (copy-on-write) цепочечное
    присваивание не меняет таблицу.
- Шумовой запуск (`patches-noise.json`): каждый seed автора +1 — разбиения `random_state` 1 → 2 и 6 → 7, логистическая
  регрессия 0 → 1, дерево и XGBoost 42 → 43 (у адаптера это seed 1).
