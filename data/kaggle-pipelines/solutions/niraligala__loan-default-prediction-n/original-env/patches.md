# Правки ноутбука niraligala/loan-default-prediction-n для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `train_v2.csv.zip`, `test_v2.csv.zip` → обучающая и отложенная части общего разбиения (`tools/parts.py`).
  Колонки из огромных целых pandas читает как `object` (и одну как `uint64`), ячейка 6 их снимает, как у автора.
- Вывод: `sampleSubmission.csv` не читается — таблица посылки строится из `id` отложенной части с колонкой `loss`
  (ячейка 50 записывает в неё `id` и предсказанный класс); ячейка 52 пишет её в `seed_a/submission.csv` вместо
  превращения в строку CSV. Ячейки 53–55 (`os.chdir('/kaggle/working')`, `to_csv` у строки — у автора падает,
  `FileLink`) пропущены.
- Совместимость: `.astype(np.bool)` → `.astype(bool)` в ячейке 13 (`np.bool` удалён в numpy 1.24). Других правок
  не понадобилось; `LogisticRegressionCV` в scikit-learn 1.9.1 предупреждает о будущей смене умолчаний, но
  умолчания прежние (l2, accuracy, lbfgs, 100 итераций).
- Шумовой запуск (`patches-noise.json`, вывод в `seed_b/`): `LogisticRegressionCV(random_state=0)` → 1.
  Разбиение автора `random_state=42` не трогается, как и в адаптере.
