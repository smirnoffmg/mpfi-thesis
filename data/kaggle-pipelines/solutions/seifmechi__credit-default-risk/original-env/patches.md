# Правки ноутбука seifmechi/credit-default-risk для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
xgboost 3.4.1, LightGBM 4.7.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба
файла полные. Журналы прогонов, на которые ссылаются правки, — в рабочей папке E71
(`/private/tmp/ces-seifmechi__credit-default-risk/`, срез 5000 строк обучающей части `s5k`).

- Ввод и вывод: `../input/home-credit-default-risk/application_train.csv`, `application_test.csv` → обучающая и
  отложенная части (`/work/train_part.csv`, `/work/test_part.csv`); посылка `submission_LR.csv` → `/work/out/`.
- Пропущены ячейки, которые только рисуют: 20, 31, 34, 38 (таблица корреляций с цветовой картой), 52, 123, 126 и 132
  (кривые ROC, матрицы ошибок, важность признаков); с ними сняты импорты matplotlib и seaborn. Остальное оставлено:
  печать статистик (17, 25, 43, 47, 58, 75, 80), простые модели с SMOTE и RFE (101), бустинг, XGBoost, лес (105–107),
  поиск логистической регрессии (113–114), поиск бустинга (117–118), посылка (135).
- Потоки (разрешённая правка совместимости, до первого запуска): `n_jobs=cpu_count()` → `n_jobs=4` в обоих поисках
  (113, 117), `n_jobs=4` у XGBClassifier (106) и RandomForestClassifier (107).
- Совместимость (20.10/7), каждая — по ошибке прогона:
  - `pd.read_csv(..., keep_date_col=True)` → без `keep_date_col` (ячейка 14): `smoke1.log`, строка 8,
    `TypeError: read_csv() got an unexpected keyword argument 'keep_date_col'` (параметр удалён в pandas 3; при
    `parse_dates=True` без `index_col` он ничего не делал).
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas автора: `smoke2.log`,
    строка 12, `_UFuncNoLoopError: ufunc 'less' ... (Float16DType, StrDType)` в `reduce_mem_usage` (строковые колонки
    pandas 3 не `object`, функция сравнивает их минимум с пределом float16).
  - `df[col].replace(..., inplace=True)` → присваивание (ячейка 67, четыре строки): ошибки нет, но под Copy-on-Write
    pandas 3 замена на выбранной колонке ничего не делает (руководство по миграции pandas: «Calling replace(...,
    inplace=True) on df["foo"] is a form of chained assignment and will not modify df under CoW»). Сверка матриц
    признаков адаптера и оригинала на полных частях без правки (`fcmp1.log`): у оригинала лишняя колонка
    `CODE_GENDER_XNA`, `DAYS_EMPLOYED` и `YEARS_EMPLOYED` различаются в 28558 ячейках обучающей части и 7226 отложенной
    (максимум `DAYS_EMPLOYED` 365243); с правкой (`fcmp2.log`) матрицы совпадают во всех ячейках, колонки и порядок те же.
- Ошибки автора на любых данных (REVIEW, правки выбраны мной):
  - ячейка 117 печатает `search.best_score_` и `search.best_params_`, а переменной `search` нет: `smoke4.log`, строка
    119, `NameError: name 'search' is not defined`. Две строки печати сняты; ячейка 118 печатает то же для `gbc`.
  - ячейка 135 берёт `application_test[['SK_ID_CURR']]`, а ячейка 67 эту колонку удалила, сохранив её в переменной
    `SK_ID_CURR`: `smoke5.log`, строка 128, `KeyError: "None of [Index(['SK_ID_CURR'] ...` → `SK_ID_CURR.to_frame()`.
    Лидерборд автора (0,713, ячейка 136) значит, что у него посылка писалась при другом порядке ячеек.
- Наша отложенная часть (02.11 e), та же правка в адаптере:
  - ячейка 90 удаляет из обучающей таблицы `NAME_INCOME_TYPE_Maternity leave` и `NAME_FAMILY_STATUS_Unknown`
    (их нет в тесте Kaggle); в срезе нет первой (`smoke3.log`, строка 94, `KeyError: "['NAME_INCOME_TYPE_Maternity
    leave'] not found in axis"`), в полной обучающей части — второй (статуса Unknown в ней нет): `errors='ignore'`.
  - отложенная часть кодируется сама по себе, как тест автора, и в ней нет `NAME_INCOME_TYPE_Businessman` (и других
    редких категорий в срезе): `smoke6.log`, строка 134, `ValueError: The feature names should match those that were
    passed during fit.` → перед `predict_proba` таблица получает колонки обучающей в их порядке, недостающая — 0.
- Seed: автор задаёт `random_state=1` у SMOTE и обеих логистических регрессий (113); в шумовом запуске у этих трёх
  `random_state=101`. Seed разбиения (27), фолдов (1) и выбора кандидатов поиска (1) у автора закреплены и не меняются.
  SMOTE в ячейке 101 и бустинг в поиске 117 без seed — они в посылку не идут, оставлены как есть.
