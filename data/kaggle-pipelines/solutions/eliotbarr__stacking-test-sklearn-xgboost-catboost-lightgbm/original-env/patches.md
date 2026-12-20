# Правки скрипта eliotbarr/stacking-test-sklearn-xgboost-catboost-lightgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
CatBoost 1.2.10, LightGBM 4.7.0).

- Ввод: `application_train.csv`, `application_test.csv` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`); из них оставлены колонки исходной таблицы заявок (`filter(regex='^(?!prev_)')`: адаптер держит
  в кадре средние `previous_application` с префиксом `prev_`, скрипт строит их сам). `previous_application.csv` —
  строки клиентов обеих частей, текст строк без изменений и в порядке файла (как в адаптере): коды `pd.factorize`
  и средние по клиенту считаются по тем же строкам.
- Вывод: `first_submission.csv` — в каталог `$OUT` (импорт `os`).
- Совместимость, без изменения логики: снят `from sklearn.cross_validation import KFold` (модуля нет с
  scikit-learn 0.20; строкой ниже автор всё равно импортирует `KFold` из `sklearn.model_selection`, и работает
  именно он); `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года
  (иначе `dtype == 'object'` не находит текстовых колонок и они уходят в модели строками).
- Не изменено: `LogisticRegression()` по умолчанию (в окружении — lbfgs), ключ `silent` xgboost (предупреждение),
  неиспользуемая обёртка LightGBM, печать CV, журнал CatBoost.
- Шумовой запуск (`patches-noise.json`): `SEED = 0` → `SEED = 1` (фолды и все четыре модели).
