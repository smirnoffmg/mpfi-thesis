# Правки скрипта tunguz/rgf-target-encoding-0-282-on-lb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, rgf_python 3.12.0,
собран из sdist: колеса под arm64 нет).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), `na_values="-1"`
  автора оставлено. Части пишет `tools/parts.py` из кадра адаптера, где «-1» уже пропуск, поэтому `ps_car_02_cat`
  в обоих файлах читается как float — как в train.csv и test.csv соревнования (в обоих по 5 пропусков). Без этого
  единственный «-1» общей выборки (обучающая часть) сделал бы колонку float только в train, и строки комбинации
  `ps_reg_01_plus_ps_car_02_cat` в двух частях не совпали бы ("0.7_1.0" и "0.7_1").
- Вывод: `rgf_valid.csv` и `rgf_submit.csv` → в рабочую папку (`/work/` в patches.json заменяется на неё при запуске);
  посылка — в `seed_a/` или `seed_b/`, out-of-fold `rgf_valid.csv` — рядом, не в папке посылки.
- Совместимость, без изменения логики: снят `from numba import jit` и декоратор `@jit` у `eval_gini` (numba нет в
  окружении; gini только печатается); `y_valid_pred = 0*y` → `0*y.astype(float)` (pandas 3 не кладёт float в
  целую Series, старый pandas молча повышал тип; это out-of-fold, не посылка); `rm -rf /tmp/rgf/*` заменён на `pass`
  (уборка временных файлов RGF, которые на Mac лежат в `$TMPDIR/rgf`; модель не затрагивает, а чужие файлы в /tmp
  удалять нельзя).
- Шумовой запуск: `KFold(..., random_state = 1, ...)` → `random_state = 2`. RGF случайности не использует;
  `np.random.seed(0)` питает только шум target encoding с `noise_level=0`, не менялся.
