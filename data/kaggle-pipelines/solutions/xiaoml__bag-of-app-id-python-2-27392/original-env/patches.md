# Правки скрипта xiaoml/bag-of-app-id-python-2-27392 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/gender_age_train.csv` → `/work/train_part.csv`, `gender_age_test.csv` → `/work/test_part.csv`
  (общая отложенная часть, 20.10/2). В обучающей части нет `gender` и `age` (TRAIN_ONLY кадра), зато есть колонки
  кадра (марка, модель, `n_events`, `apps`), которых не было в файле автора: обе части читаются с
  `usecols=["device_id", "group"]` / `["device_id"]`, строка `train.drop(["age", "gender"], ...)` заменена
  комментарием. `phone_brand_device_model.csv` — из архива соревнования (`/data/`).
  `events.csv` и `app_events.csv` — таблицы соревнования, ограниченные устройствами кадра (обучающая часть и
  отложенная): события этих устройств и записи `app_events` этих событий. В нашем разбиении устройств из теста
  Kaggle нет, как нет и самого `gender_age_test.csv`; у автора их приложения дали бы словарю столбцы, нулевые на
  всех наших устройствах.
- Вывод: посылка в `/work/out/fine_tune.csv` без gzip, с колонкой `group` — argmax вероятностей
  (`result.idxmax(axis=1)`), по ней идёт сравнение меток. При запуске `/work/out/`, `/work/` и `/data/` заменяются
  папкой запуска (`seed_a`, `seed_b`), рабочей папкой и `dataset/kaggle_data/talkingdata-mobile-user-demographics/data/`.
- Совместимость, без изменения логики: `np.str` → `str` (удалён в numpy 1.24; в `dtype=` значит то же);
  `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён). `silent` xgboost 3.4 не знает и
  предупреждает; `f1.columns.values[1] = "feature"` в pandas 3.0.6 работает как прежде.
- Шумовой запуск: единственный seed скрипта — `train_test_split(..., random_state=10)`, от которого зависит отбор
  признаков; во втором запуске 11. У `xgb.train` seed не задан.
