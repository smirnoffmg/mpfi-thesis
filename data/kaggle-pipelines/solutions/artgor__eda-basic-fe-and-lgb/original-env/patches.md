# Правки ноутбука artgor/eda-basic-fe-and-lgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Использован один раз — проверить, что постоянная модель не ошибка переноса (решение снято, 01.11 b).

- Ввод и вывод: `folder` → `/work/`, `application_train.csv` и `application_test.csv` → обучающая и отложенная
  части общего разбиения (`train_part.csv`, `test_part.csv`), посылка в `/work/out/sub.csv`. Чтение побочных
  таблиц и `sample_submission` (ячейка 3) снято: модель ими не пользуется.
- Пропущены ячейки разведки и графиков (6–73, кроме 42, 45, 65, 68, которые строят колонки), `train.head()`
  (80), модель dart на разбиении и её важность (85, 86) — в посылку не идут; из ячеек 42, 65, 68 сняты строки
  графиков.
- Совместимость, без изменения логики: сняты импорты seaborn, wordcloud, nltk, xgboost, matplotlib (не
  используются моделью); `pd.set_option('max_columns')` → `'display.max_columns'` (pandas 3: шаблон
  неоднозначен); `pd.set_option('future.infer_string', False)` — строки как `object`, тогда `astype(str)` пишет
  пропуск как `'nan'`, как старый pandas; четыре колонки `*_CNT_SOCIAL_CIRCLE` переводятся в `object` перед
  записью `'1+'` (старый pandas делал это сам, pandas 3 запрещает); `early_stopping_rounds`, `verbose` →
  callbacks LightGBM 4; `n_jobs: 4` в параметрах LGBMClassifier.
- Шумовой запуск (`patches-noise.json`): в `params` добавлен `'random_state': 1`. Не запускался.
