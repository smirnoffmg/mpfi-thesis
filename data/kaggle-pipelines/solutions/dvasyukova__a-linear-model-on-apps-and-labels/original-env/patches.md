# Правки ноутбука dvasyukova/a-linear-model-on-apps-and-labels для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `datadir` → архивы соревнования из `dataset/kaggle_data/talkingdata-mobile-user-demographics/data/`
  (`phone_brand_device_model`, `events`, `app_events`, `app_labels` целиком, как у автора, с расширением `.csv.zip`);
  `gender_age_train.csv`, `gender_age_test.csv` → обучающая и отложенная части общего разбиения (20.10/2), из них
  читаются только колонки файлов автора (`device_id`, `group`; `device_id`).
- Вывод: посылка в `<work>/seed_a/logreg_subm.csv` (в шумовом запуске — `seed_b`, `patches-noise.json`).
- Пропущены ячейки 22, 24, 26, 28: функция `score` и подбор C на одном стратифицированном фолде (печать log loss
  и график); C = 0,02 автор фиксирует в ячейке 31, переносится итоговая модель.
- Совместимость, без изменения логики: сняты импорты seaborn и matplotlib (`%matplotlib inline` снимает
  `to_script.py`); `sklearn.cross_validation` → `sklearn.model_selection` (импорт `StratifiedKFold` нужен только
  пропущенной ячейке 22); в ячейке 31 снят `multi_class='multinomial'` — scikit-learn 1.9 удалил параметр,
  lbfgs и так строит мультиномиальную модель.
- Ширина матриц марок и моделей (ячейки 7, 9) задаётся максимальным кодом в каждой части; на общем разбиении
  она совпала у обучающей и отложенной части (131 и 1667), правка не понадобилась.
- Шумовой запуск: у модели автора нет случайности (lbfgs, без перемешивания), seed менять нечего; оригинал
  запущен дважды, отличается только каталог вывода.
