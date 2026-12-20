# Правки ноутбука kuriyaman1002/reduce-features-140-85-keeping-f1-score для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
рабочая папка — та, где лежат части.

- Ввод: `input_dir` → `./`; `train.csv` (ячейки 3 и 14), `test.csv` → обучающая и отложенная части по
  домохозяйствам (20.10/9). `tools/parts.py` зовёт `kaggle.holdout` без группы, поэтому части записаны его
  копией с `group=GROUP` (как у skooch/xgboost).
- Вывод: посылка в `out/20180801_lgbm.csv`.
- Пропущена ячейка 18 (pickle модели в `../working/`).
- Совместимость: снят импорт matplotlib (`%matplotlib inline` снимает `to_script.py`); `pd.concat(...,
  join_axes=[test_Id.index])` (убран в pandas 1.0) → `pd.concat(...).reindex(test_Id.index)`: индексы обеих
  частей — Id отложенной части, результат тот же.
- Строки pandas 3 правки не требуют: прогон с `future.infer_string = False` дал побитово ту же посылку.
- Шумовой запуск: `random_state=0` у `LGBMClassifier` → `1`; `random_state=0` у `train_test_split` не тронут.
- Сравнение: `tools/compare.py` считает ROC AUC и метки по доле класса — для четырёх классов не годится;
  сравнение сделано его копией для многоклассовой задачи: метки как есть, macro F1 по главам домохозяйств,
  строки оригинала сопоставлены по `Id`.
