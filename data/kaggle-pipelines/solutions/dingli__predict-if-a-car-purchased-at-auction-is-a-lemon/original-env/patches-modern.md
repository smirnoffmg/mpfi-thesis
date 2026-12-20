# Правки ноутбука dingli/predict-if-a-car-purchased-at-auction-is-a-lemon для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод и вывод: `../input/DontGetKicked/training.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и
  отложенная части общего разбиения, рабочий каталог — каталог частей); посылка в `out/Submissions_lgbm.csv`;
  снят `print(os.listdir(...))` каталога ввода.
- Пропущены ячейки разведки и печати (5–7, 9–11, 14, 17, 25), сравнение шести моделей на разбиении автора 85/15
  (ячейка 28: только выбирает модель, ячейка 30 переобучает её с нуля на всех строках) и нейросеть Keras (32–34,
  автор от неё отказывается, ячейка 35). Ячейка 28 определяла `lgbm`; в ячейку 30 добавлено `lgbm = LGBMClassifier()` —
  тот же конструктор, что в ячейке 28.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки читаются как object, как
  в pandas автора (иначе `select_dtypes(include='object')` не видит текстовых колонок); сняты импорты seaborn,
  matplotlib, graphviz (только графики), xgboost (только сравнение в ячейке 28), tensorflow (только сеть);
  `fillna(..., inplace=True)` на колонке → присваивание (pandas 3, copy-on-write); `OneHotEncoder(sparse=...)` →
  `sparse_output`, `get_feature_names` → `get_feature_names_out` (scikit-learn 1.2+).
- Шумовой запуск: `LGBMClassifier()` → `LGBMClassifier(random_state=1)`. У автора seed не задан; при настройках
  LightGBM по умолчанию (без бэггинга и подвыборки признаков) seed ничего не меняет.
