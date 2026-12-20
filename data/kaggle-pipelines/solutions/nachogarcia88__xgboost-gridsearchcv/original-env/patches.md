# Правки ноутбука nachogarcia88/xgboost-gridsearchcv для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1)
из рабочей папки сверки.

- Ввод: `../input/training.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `check_agreement.csv`, `check_correlation.csv` → таблицы организаторов как они есть (`*.csv.zip` из
  `dataset/kaggle_data/flavours-of-physics/data/`, ссылками в рабочей папке). Ноутбук только добавляет им признаки и
  дальше их не использует. `os.listdir("../input")` → `os.listdir(".")` (печать содержимого папки ввода).
- Вывод: посылка в `out/`.
- Совместимость: правок не понадобилось.
- Seed: у автора `xgb.XGBClassifier()` без seed (по умолчанию 0) и без подвыборок строк и колонок, так что модель от
  seed не зависит; запуск автора — как есть. Шумовой запуск: `xgb.XGBClassifier()` → `xgb.XGBClassifier(random_state=1)`
  (правка поверх скрипта после `to_script.py`).
