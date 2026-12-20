# Правки ноутбука aliazimieco/carvana-pipeline-3 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2).
Ноутбук выполняется целиком: и часть на 80 % обучающей таблицы (ячейки 2–59, из неё берутся списки колонок ячейки 23),
и переобучение на всей таблице с последней посылкой (ячейки 60–70), которая и переносится (21.10/1).

- Ввод и вывод: `/kaggle/input/DontGetKicked/training.csv` (ячейки 2 и 60), `test.csv` (ячейки 47 и 61) → обучающая
  и отложенная части (`/work/train_part.csv`, `/work/test_part.csv`); после обучения `pipe_2` в ячейке 69 вероятности
  `pipe_2.predict_proba(test)[:, 1]` пишутся в `/work/out/proba.csv` для сверки по AUC. Посылки `submission.csv`
  (ячейки 59 и 70) и CSV ячейки 19 остаются в рабочей папке запуска.
- Пропущена ячейка 1 (проверка sklearn и scorecardbundle с `!pip install`; scorecardbundle нужен только
  закомментированному ChiMerge).
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки читаются как object, как
  в pandas автора (от этого зависят `select_dtypes` автора); в ячейке 10 `drop(columns=drop_list_3, axis=1)` →
  `drop(columns=drop_list_3)` (pandas 3 запрещает `axis` вместе с `columns`, старый pandas `axis` при `columns`
  не смотрел); снят импорт xgboost (ячейка 33; xgboost нужен только закомментированному пайплайну ячейки 45).
- Шумовой запуск: `IsolationForest(contamination=0.01, random_state=42)` → 43 в `outlier_handling` (ячейка 11);
  других случайных шагов в переносимой части нет (разбиение ячейки 4 с `random_state=1` влияет только на 80 %-часть
  и в обоих запусках авторское). Адаптер на сиде s даёт Isolation Forest 42 + s, сид 0 — авторский.
- `/work/` при запуске на Mac подставляется путём рабочей папки, `/work/out/` — папкой `seed_a` или `seed_b`.
