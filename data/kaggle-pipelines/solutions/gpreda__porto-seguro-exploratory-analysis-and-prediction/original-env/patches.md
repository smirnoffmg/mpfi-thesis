# Правки ноутбука gpreda/porto-seguro-exploratory-analysis-and-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0, xgboost 3.4.1).
Файлы: `patches.json` — запуск автора (`/work/seed_a/stacked.csv`), `patches-noise.json` — шумовой запуск
(`/work/seed_b/stacked.csv`). Оба полные; `/work/` — заполнитель, подставляется в выводе `to_script.py`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (общее разбиение 20.10/2);
  посылка → `/work/seed_a/stacked.csv` (каталог создаётся тут же), `float_format='%.17g'`.
- Пропущены ячейки, которые только рисуют и ничего не дают посылке: 24, 31, 34, 37, 39, 43, 45, 49, 51, 55, 57, 59, 61;
  вместе с ними снят импорт matplotlib и seaborn. Ячейки 31 и 39 берут `trainset.sample(frac=0.05)` из глобального numpy
  только для графика; другого потребителя глобального numpy до шума ячейки 71 нет.
- Оставлено всё остальное, в том числе печать `cross_val_score` каждого фолда и стекера в ячейке 85 (в адаптер не
  перенесена: клоны, в посылку не попадают).
- Потоки: `xgb_params['nthread'] = 4`. Ключ автора `num_threads` xgboost не знает (в журнале запуска: Parameters not used),
  бустинг шёл бы без ограничения; ключ автора оставлен. LightGBM ограничен самим автором (`num_threads = 4`).
- Решение 01.11 (a): шум `add_noise` ячейки 71 — глобальный `np.random.randn` без seed. Перед вызовом `target_encode`
  добавлен `np.random.seed(0)`; в адаптере `RandomState(s)` с той же последовательностью (обучающие строки, затем отложенные).
- Совместимость, по ошибке запуска: `from sklearn.preprocessing import Imputer` снят (`ImportError: cannot import name
  'Imputer' from 'sklearn.preprocessing'`, журнал первого пробного запуска, строка импорта 5 скрипта). `Imputer` в ноутбуке нигде не вызывается.

Других ошибок на пробном и полных запусках не было; `inplace=True` на выбранной колонке в ноутбуке нет.

Шумовой запуск (`patches-noise.json`), то же отображение seed, что в адаптере при s = 1: `np.random.seed(1)`,
`lgb_params1/2/3['seed'] = 315` (автор 314), `xgb_params['random_state'] = 1` (у автора умолчание библиотеки, seed 0).
Seed фолдов и прореживания (314) автор задал сам, они не меняются.
