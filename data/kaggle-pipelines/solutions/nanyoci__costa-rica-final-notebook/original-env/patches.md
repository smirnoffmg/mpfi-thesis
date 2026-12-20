# Правки ноутбука nanyoci/costa-rica-final-notebook для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0). `patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; каждый файл
полный, пути записаны через `/work/`.

- Ввод: `train.csv`, `test.csv` (ячейка 2) и повторное чтение `test.csv` ради `Id` (ячейка 75) → обучающая
  и отложенная части по домохозяйствам (20.10/9).
- Вывод: промежуточные `test_final_v1.csv`, `train_final_v1.csv`, `train_test.csv` (ячейки 70, 71, 74) и посылка
  `submission.csv` (ячейка 91) → `/work/out/`; посылка с `float_format='%.17g'` (метки целые, на них не влияет).
- Пропущена ячейка 34: только график по `tipovivi`, `own_variables` больше нигде не используется; с ней ушёл
  импорт matplotlib. Снят импорт seaborn (в ноутбуке не используется).
- Ограничение потоков: `n_jobs=-1` → `n_jobs=4` у шести конструкторов (XGBoost, лес, LightGBM в ячейках 82–84
  и 87); на машине работают другие прогоны. user/real прогонов 1,0–1,2, вложенных пулов нет.
- Совместимость (20.10/7), каждая правка — после ошибки прогона (`run_a.log` по ходу правок):
  1. `train.append(test, ignore_index = True)` → `pd.concat([train, test], ignore_index = True)` (ячейка 8):
     `AttributeError: 'DataFrame' object has no attribute 'append'` (pandas 2 убрал `append`).
  2. `...groupby('idhogar').transform("count")` → `.iloc[:, 0]` (ячейка 67):
     `ValueError: Columns must be same length as key` — в одну колонку записывается вся таблица счётчиков.
     Берётся первая колонка (`Id`), её счётчик — число взрослых домохозяйства; так же у принятого
     skooch__xgboost. Как это делал pandas автора, не проверено; любая колонка без пропусков даёт то же число.
  3. xgboost: `early_stopping_rounds` и метрика переданы модели через `_xgb_fit`, а не `fit` (ячейки 82, 87):
     `TypeError: XGBClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'`. Метрика автора
     обёрнута под сигнатуру `(y_true, y_pred)`: метки `multi:softmax` превращаются в one-hot, `argmax` автора
     возвращает их же; у `multi:softprob` (ячейка 82) приходит матрица вероятностей, как у автора.
  4. LightGBM: `early_stopping_rounds` → `callbacks=[lgb.early_stopping(500, verbose=False)]` (ячейка 84):
     `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'`.
  5. LightGBM: `verbose` убран из параметров `fit` (ячейка 84):
     `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'verbose'`.
- Не правилось (дрейф без ошибки, одинаков в адаптере и оригинале): LightGBM 4 передаёт пользовательской
  метрике многоклассовой задачи матрицу (n, 4), и `reshape(4, -1)` автора её перемешивает; ранняя остановка
  всё равно заканчивается по первой метрике `multi_logloss` (500 раундов больше 300 деревьев): на отборочной
  модели best_iteration 31 и с метрикой автора, и без неё. `silent` LightGBM 4 не знает и пишет предупреждение.
  xgboost минимизирует метрику автора (её имя не в списке максимизируемых), поэтому каждый XGBoost
  предсказывает по итерации с наименьшим macro F1 на валидации; старый xgboost с `feval` и `maximize=False` по
  умолчанию делал так же (не проверено).
- `warnings.filterwarnings("ignore")` автора оставлен; диагностический прогон без него (не хранится) не показал
  `ChainedAssignmentError`, а его посылка совпала с посылкой `run_a` побайтно.
- Seed: автор задаёт все сам — `np.random.seed(seed=217)` (ячейка 0, им тянутся валидационные строки в
  `split_data`) и `random_state=217`, `217+i` у всех моделей. Шумовой прогон: `np.random.seed(seed=317)`,
  `random_state=317`, `317+i`.
