# Правки скрипта sheboke93/santander-46-features-add-andrew-s-feature для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; каждый файл полный.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2).
- Вывод: `reduced_set_submission.csv` → `/work/out/reduced_set_submission.csv`.
- Ограничение потоков: в `lgb_params` добавлено `'num_threads': 4` (разрешённая правка: машину делят три агента);
  после пробного запуска user/real = 9,24/7,99 ≈ 1,2, вложенных пулов нет.
- Совместимость: `early_stopping_rounds=100, verbose_eval=50` в `lgb.train` → `callbacks=[lgb.early_stopping(100),
  lgb.log_evaluation(50)]`. Ошибка первого пробного запуска (лог smoke.log):
  `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'` — LightGBM 4 убрал эти аргументы.
- Ничего не пропущено: печать версии, оценки фолдов и OOF остаются в запуске.
- Шумовой запуск (`patches-noise.json`): `'seed': 3` → `'seed': 4`. `KFold(random_state=1)` автора не меняется.
