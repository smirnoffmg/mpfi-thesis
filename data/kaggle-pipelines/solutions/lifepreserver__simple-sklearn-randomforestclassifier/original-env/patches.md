# Правки скрипта lifepreserver/simple-sklearn-randomforestclassifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Два файла правок,
каждый полный: `patches.json` — запуск автора (seed 0), `patches-noise.json` — шумовой запуск (seed 1);
различаются только `random_state` и папкой вывода.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения, `tools/parts.py`); `../input/sample_submission.csv` → `/work/sample_submission.csv`,
  его строит `make_sample_submission.py WORK_DIR` из Id отложенной части (Response 8, как в файле Kaggle), в том
  же порядке строк: автор кладёт предсказания в посылку по позиции (строки 39–41).
- Вывод: `sub2.csv` → `/work/seed_a/sub2.csv` (шумовой запуск — `/work/seed_b/sub2.csv`), `float_format='%.17g'`.
- Потоки: `n_jobs = -1` → `n_jobs = 4` (строка 29; разрешённая правка совместимости, соседние агенты делят ядра).
  Вложенных пулов нет: user/real полных прогонов 2,97 и 2,97 (15,79/5,31 и 17,27/5,81) при n_jobs 4.
- Seed (01.11 a): автор не задаёт seed лесу; запуск автора — `random_state = 0`, шумовой — `random_state = 1`.
- Хеш (01.11 a): `hash(str(x))` в `do_treatment` (строка 18) солится заново в каждом процессе (PYTHONHASHSEED),
  так что коды `Product_Info_2` и их порядок меняются от запуска к запуску; заменён на фиксированный хеш
  `blake2b` (8 байт, знаковое целое) — тот же, что в адаптере. Одного PYTHONHASHSEED для этого недостаточно.
- Совместимость (20.10/7): `pd.set_option('future.infer_string', False)` после импортов — строки как `object`,
  как их читал pandas автора. Без неё pandas 3 читает `Product_Info_2` как `str`, проверка
  `dtype == np.dtype('O')` её пропускает, и лес падает: `ValueError: could not convert string to float: 'E1'`
  (пробный прогон на 10000 строк, последняя строка лога).
- Ничего не пропущено: у скрипта нет графиков и печати.
