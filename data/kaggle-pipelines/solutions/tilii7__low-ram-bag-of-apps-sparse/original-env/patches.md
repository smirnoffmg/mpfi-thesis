# Правки скрипта tilii7/low-ram-bag-of-apps-sparse для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/app_labels.csv`, `app_events.csv`, `events.csv`, `phone_brand_device_model.csv` → архивы
  соревнования из `dataset/kaggle_data/talkingdata-mobile-user-demographics/data/` (целиком, как у автора);
  `gender_age_train.csv`, `gender_age_test.csv` → обучающая и отложенная части общего разбиения (20.10/2),
  из них читаются только колонки файлов автора, которые скрипт использует (`device_id`, `group`; `device_id`):
  в частях уже есть марка, модель и `app_lab`, и слияние с `pbd` дало бы колонки с суффиксами.
- Вывод: посылка в `<work>/seed_a/test_Result.csv` (в шумовом запуске — `seed_b`).
- Совместимость, без изменения логики: `np.str` → `str` (удалён в numpy 2);
  `sklearn.cross_validation` → `sklearn.model_selection`; `pd.set_option('future.infer_string', False)` —
  строки как `object`, `astype(str)` пропуска даёт `'nan'`, как в pandas 2016 года (в pandas 3 пропуск остаётся
  пропуском и `" ".join` падает); в двух `pd.merge` снят `left_index=True` (pandas 3 не принимает его вместе с
  `on`; в pandas 0.18 при `how='left'` он не участвовал ни в ключах, ни в индексе результата — слияние шло по
  `device_id`); `ntree_limit=gbm.best_iteration` → `iteration_range=(0, gbm.num_boosted_rounds() - 1)`: без
  ранней остановки xgboost 0.60 ставил `best_iteration = nboost - 1` (training.py v0.60), xgboost 3 его не
  определяет, а `ntree_limit` удалён. `silent` оставлен: xgboost 3 только предупреждает о нём.
- Несеянный шаг автора (решение пользователя 01.11 (а)): `train_test_split(..., train_size=.80)` получил
  `random_state=0` в запуске автора и `random_state=1` в шумовом (`patches-noise.json`). Своей случайности у
  бустинга нет (без subsample и colsample).
