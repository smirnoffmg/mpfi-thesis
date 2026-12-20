# Правки скрипта autoptr/learning-pandas-follow-by-experts-i для E71 (20.10/7)

Оригинал — скрипт Kaggle (`.py` с комментариями ноутбука), запускается в окружении адаптера (Python 3.12,
pandas 3.0.6, scikit-learn 1.9.1). Номера строк — строки `original/learning-pandas-follow-by-experts-i.py`.

- Ввод: `../input/gender_age_train.csv` → `/work/train_part.csv`, `../input/gender_age_test.csv` →
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения 20.10/2, `tools/parts.py`);
  `phone_brand_device_model.csv` — из архива соревнования (`/data/phone_brand_device_model.csv.zip`).
- Вывод: посылка в `/work/out/pbm_subm.csv`. При запуске `/work/out/`, `/work/` и `/data/` заменяются путями
  папки запуска (`seed_a`, `seed_b`), рабочей папки и `dataset/kaggle_data/talkingdata-mobile-user-demographics/data/`.
- Сняты строки разведки, графиков и бенчмарков (у скрипта нет ячеек, поэтому блоки строк заменяются пустой
  строкой): 9 (`%matplotlib inline` — не Python), 12–14 (импорты seaborn и matplotlib), 47–63, 68–81 (1/n и доли
  классов с KFold), 84–104 (разбор дублей; строка 101 `dev = _.index` берёт последний вывод IPython и в скрипте
  не работает), 106–108, 115–192 (популярность брендов, графики), 195–259 (`GenderProb` и кривые
  `prior_weight`), 279–313 (кривые `prior_weight` и 10-кратная CV смеси). Остаются чтение данных, кодирование
  цели (65–67), телефоны без дублей (83, 105), коды бренда и бренд+модели (110–114), `ptrain` (194),
  `GenderAgeGroupProb` (260–278) и итоговая посылка (317–325) — тот же набор, что у
  gouxute1/brand-and-model-based-benchmarks-9a468fec.
- Совместимость, без изменения логики: `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён;
  KFold нужен только снятым строкам).
- Шумовой запуск: в оставшемся коде нет seed (KFold с `random_state=0` — только в снятых строках), модель
  детерминирована; второй запуск — повтор.
