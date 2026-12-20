# Правки скрипта alexxanderlarko/extratreesclassifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`); `../input/sample_submission.csv` → `/work/sample_submission.csv`, который пишет
  `make_sample_submission.py WORKDIR` из `test_part.csv` (QuoteNumber в порядке отложенной части, цель 0).
- Вывод: `extc_p.csv` → `/work/out/extc_p.csv`.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2015 года (иначе проверка `dtype=='object'` не находит текстовых колонок); `sklearn.cross_validation` →
  `sklearn.model_selection` (модуль удалён; `train_test_split` в скрипте вызывается, но результат не используется);
  `.ix` удалён из pandas: `train.ix[train_sample]` → `.loc` (индекс целочисленный, `.ix` брал по меткам),
  `train.ix[:, 0:299]` → `.iloc` (метки колонок строковые, `.ix` с целочисленным срезом брал по позиции; берутся
  все 299 колонок); `n_jobs=4` у `ExtraTreesClassifier` (результат от него не зависит).
- Сиды (решение 01.11 a): выборка 40 000 строк с возвращением (`np.random.choice`, строки 15–16) и лес в оригинале
  без сида. Запуск автора (`patches.json`): `np.random.seed(0)` перед выборкой и `random_state=0` у леса;
  шумовой запуск (`patches-noise.json`): `np.random.seed(1)` и `random_state=1`. Адаптер при сиде модели s берёт
  `np.random.RandomState(s).choice` и `random_state=s`, то есть сид 0 автора — сид 0 адаптера.
