# Правки ноутбука mohammadnaserian/don-t-get-kicked-pipeline для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2).

- Ввод и вывод: `/kaggle/input/DontGetKicked/training.csv`, `test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка `submission.csv` (метки `pipe.predict`) → `/work/submission.csv`,
  рядом в `/work/out/proba.csv` пишутся вероятности `pipe.predict_proba(test)[:, 1]` для сверки по AUC.
- Пропущены: ячейка 31 (кодировщики и импорт xgboost, которыми посылка не пользуется), 32–35 (pip, два пайплайна
  LightGBM с RFECV и поиск по сетке на GPU — их модели в `pipe` и `best_model`, посылка их не берёт: `pipe`
  переопределяет ячейка 36), 37–39 (pip и сеть Keras в `pipeline`, не в `pipe`), 40 (показ `pipe`). Посылка ячейки 50
  предсказывает `pipe` ячейки 36 — логистическую регрессию после RandomOverSampler (21.10/1).
- Совместимость: `pd.set_option('future.infer_string', False)` — строки читаются как object, как в pandas автора;
  `fillna('unknown', inplace=True)` на колонке PRIMEUNIT/AUCGUART → присваивание (pandas 3, copy-on-write, иначе
  пропуски остаются); перед заменой выбросов медианой колонка приводится к float (pandas 3 не кладёт дробную медиану
  в int64, старый pandas молча повышал тип до float — значения те же). Предупреждение scikit-learn 1.9 об устаревшем
  `penalty='elasticnet'` оставлено как есть.
- Шумовой запуск: `IsolationForest(random_state=42)` → 43, `LogisticRegression(random_state=8)` → 9,
  `RandomOverSampler(random_state=8)` → 9; разбиение ячейки 5 (`random_state=42`) в обоих запусках авторское.
  Адаптер на сиде s даёт 42 + s и 8 + s, сид 0 — авторский.
- `/work/` при запуске на Mac подставляется путём рабочей папки, `/work/out/` — папкой `seed_a` или `seed_b`.
