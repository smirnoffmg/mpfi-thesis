# Правки ноутбука dhruv1234/givemesomecredit-auc-0-86721 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
xgboost 3.4.1, tensorflow 2.21.0, keras 3.15.1, statsmodels 0.15.0). `patches.json` — запуск с seed автора,
`patches-noise.json` — шумовой запуск; файлы различаются только seed моделей (см. «Seed»). `/work/` при запуске
на Mac подставляется путём рабочей папки.

## Ввод и вывод

- `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`).
- Ячейка 3: строка `test = test.drop('SeriousDlqin2yrs', axis=1)` снята — в отложенной части цели нет (в `cs-test.csv`
  колонка была пустой).
- Ячейки 38 и 55: вместо `sampleEntry.csv` таблица посылки собирается из колонки `Unnamed: 0` отложенной части
  (файла-образца на эти строки нет); посылки `result.csv` (ячейка 38) и `submit.csv` (ячейка 55) пишутся в
  `/work/out/` с `float_format='%.17g'`. В ячейку 55 добавлена печать класса отправленной модели (`submitted model ...`).

## Пропущенные ячейки (только графики и показ, в посылку ничего не идёт)

7, 8 (missingno, distplot), 20, 22, 24, 26, 29, 30, 31, 33 (графики разведки), 39 (таблица и график важности
признаков), 51 (график AUC моделей), 53 (матрица ошибок), 54 (ROC-кривая). Из ячеек 11 и 12 сняты только строки
heatmap (`plt.figure`, `sns.heatmap`, `plt.title`); корреляции, VIF (13), тесты Краскела — Уоллиса (16, 18),
`VarianceThreshold` (10) выполняются. Вместе с пропущенными графиками сняты импорты matplotlib, seaborn и missingno
(строка `!pip install missingno` — shell-команда, `to_script.py` её не переносит). Всё остальное выполняется:
10-кратная `cross_val_score` (36), бустинг из 250 деревьев и посылка `result.csv` (38), шесть `GridSearchCV`
(42–48), `StackingClassifier` (52) и сеть Keras после последней посылки (56–57).

## Совместимость (20.10/7), после ошибки

- Ячейка 52: `all_models = (('gb', gb), ('xg', xg))` → список. Ошибка первого пробного запуска (10 000 строк):
  `sklearn.utils._param_validation.InvalidParameterError: The 'estimators' parameter of StackingClassifier must be an
  instance of 'list'. Got (('gb', GradientBoostingClassifier(random_state=0)), ...` (`run.py`, строка 325,
  `model.fit(xtrain, ytrain)`). Стекинг печатает только свой AUC и в посылку не идёт.

## Ограничение потоков (разрешённая правка, внесена до первого запуска)

- `XGBClassifier()` → `XGBClassifier(n_jobs=4)` (ячейка 44), `RandomForestClassifier()` → `n_jobs=4` (ячейка 46);
  ячейка 56: перед импортом Keras `tf.config.threading.set_intra_op_parallelism_threads(4)` и
  `set_inter_op_parallelism_threads(1)`. Результат xgboost (hist) и обучения леса от числа потоков не зависит;
  user/real пробного запуска 0,57, полного — 1,10, вложенных пулов нет.

## Seed

- Сплит автора (`random_state=1234`, ячейка 35) и `RandomOverSampler(random_state=21)` (ячейка 37) не меняются.
- Автор не задаёт seed моделям `GradientBoostingClassifier()`, `RandomForestClassifier()`, `AdaBoostClassifier()`,
  `DecisionTreeClassifier()` (ячейки 45–48): по 01.11 (a) они получают `random_state=0` в запуске автора и
  `random_state=1` в шумовом. У `XGBClassifier()` seed библиотеки по умолчанию (0): в запуске автора он остаётся
  умолчанием (05.11 m), в шумовом `random_state=1`. `LogisticRegression()` (lbfgs) seed не использует.
- Без seed остаются по 05.11 (p): `base_model = GradientBoostingClassifier(n_estimators=250)` ячеек 36 и 38 — его
  оценки печатаются, а посылка `result.csv` не переносится (21.10/1: последняя — `submit.csv`); сеть Keras ячейки 56,
  обученная после последней посылки. Ни одна из этих случайностей не доходит до `submit.csv`: модели ячеек 43–48
  получают свои `random_state`, разбиение в `GridSearchCV(cv=None)` — `StratifiedKFold` без перемешивания.
