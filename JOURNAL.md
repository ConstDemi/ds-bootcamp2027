# Журнал экспериментов

Лучшая эпоха определяется по максимальной Macro-F1 на 3 621 диалоге `val`. При равных значениях предпочтение получает эпоха с меньшим loss. По правилам [TASK.md](TASK.md) F1 рассчитывается по точному совпадению текста цены отдельно для каждой из четырёх категорий. Итоговая метрика равна среднему этих значений. Accuracy учитывает и правильные ответы `NONE`.

## 13 декабря 2026

Дообучение охватывало все слои энкодера и слой предсказания границ. Задача состояла в том, чтобы определить начало и конец цены или вернуть `NONE`. Для всех запусков на 1 000 диалогов использовалась одна выборка, стратифицированная по категории и наличию цены. Для AdamW скорость обучения на первых 10% шагов увеличивалась до пикового значения 2e-5. Если не указано иное, использовался seed 42.

| Модель | Строк train | Эпох | Лучшая эпоха | Val loss | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| [RuBERT](checkpoints/rubert_1000_10_best.pt) | 1 000 | 10 | 7 | 0,4189 | 91,63% | 76,17% |
| [RuModernBertSmall](checkpoints/rumodernbert_small_1000_10_best.pt) | 1 000 | 10 | 4 | 0,3432 | 91,41% | 74,25% |
| [BaseTripleMerge, dropout 0](checkpoints/rumodernbert_base_triple_merge_1000_10_best.pt) | 1 000 | 10 | 9 | 0,3719 | 93,12% | 79,44% |
| [BaseTripleMerge, dropout 0,1](checkpoints/rumodernbert_base_triple_merge_1000_10_dropout_01_best.pt) | 1 000 | 10 | 7 | 0,2612 | 93,15% | 80,36% |
| [ai-forever/ruRoberta-large](checkpoints/ruroberta_large_1000_10_best.pt) | 1 000 | 10 | 7 | 0,3082 | 93,37% | 80,15% |
| [ai-forever/ruBert-large](checkpoints/rubert_large_1000_10_best.pt) | 1 000 | 10 | 7 | 0,3361 | 93,26% | 80,90% |
| [BaseTripleMerge, dropout 0](checkpoints/rumodernbert_base_triple_merge_1000_3_dropout_00_best.pt) | 1 000 | 3 | 3 | 0,2393 | 91,96% | 77,67% |
| [BaseTripleMerge, dropout 0,1](checkpoints/rumodernbert_base_triple_merge_1000_3_dropout_01_best.pt) | 1 000 | 3 | 3 | 0,2327 | 91,19% | 76,18% |
| [RuBERT](checkpoints/rubert_best.pt) | 19 876 | 3 | 3 | 0,1732 | 95,42% | 85,31% |
| [BaseTripleMerge, seed 42](checkpoints/rumodernbert_base_triple_merge_full_best.pt) | 19 876 | 3 | 3 | 0,1554 | 96,38% | 88,32% |
| [BaseTripleMerge, seed 123](checkpoints/rumodernbert_base_triple_merge_full_seed123_best.pt) | 19 876 | 3 | 2 | 0,1452 | 96,08% | 89,60% |
| [BaseTripleMerge, seed 777](checkpoints/rumodernbert_base_triple_merge_full_seed777_best.pt) | 19 876 | 3 | 2 | 0,1365 | 96,38% | 88,62% |
| [BaseTripleMerge с категорией](checkpoints/rumodernbert_base_triple_merge_full_vertical_best.pt) | 19 876 | 3 | 2 | 0,1212 | 96,24% | 88,07% |
| [BaseTripleMerge с весами в loss](checkpoints/rumodernbert_base_triple_merge_full_weighted_best.pt) | 19 876 | 3 | 3 | 0,1515 | 96,30% | 87,10% |
| [BaseTripleMerge с классификатором](checkpoints/rumodernbert_base_triple_merge_full_multitask_best.pt) | 19 876 | 3 | 3 | 0,1219 | 96,82% | 88,26% |
| [BaseTripleMerge, T4, dropout 0](https://colab.research.google.com/drive/1R7fSKrahix1s61-6wdvE-QQU9ZnsyIKB?usp=sharing#scrollTo=w9WxZNYMXyzY) | 19 876 | 5 | 3 | 0,1835 | 96,11% | 88,27% |
| [BaseTripleMerge, T4, dropout 0,1](checkpoints/rumodernbert_base_triple_merge_full_t4_history.csv) | 19 876 | 5 | 4 | 0,1307 | 96,44% | 88,75% |
| [ai-forever/ruBert-large](checkpoints/rubert_large_full_best.pt) | 19 876 | 3 | 2 | 0,1488 | 95,77% | 86,06% |

При обучении на 1 000 диалогах ruRoberta-large опередила BaseTripleMerge без dropout на 0,71 процентного пункта по Macro-F1. С 7-й по 10-ю эпоху Macro-F1 менялась от 75,35% до 80,15%. Одного запуска недостаточно, чтобы оценить устойчивость преимущества. Для ruRoberta-large идентификатор `<pad>` соответствовал значению из токенизатора (0). При обучении применялся gradient checkpointing.

На той же тысяче диалогов [ruBert-large](checkpoints/rubert_large_1000_10.ipynb) опередила [ruRoberta-large](checkpoints/ruroberta_large_1000_10.ipynb) на 0,75 процентного пункта по Macro-F1, хотя дала на четыре точных ответа меньше. F1 выросла в трёх категориях, больше всего в Services (с 60,61% до 63,04%). При обучении ruBert-large сохранялся исходный регистр текста и применялся gradient checkpointing.

При обучении на всём `train` [BaseTripleMerge](checkpoints/rumodernbert_base_triple_merge_full.ipynb) опередила [ruBert-large](checkpoints/rubert_large_full.ipynb) на 2,26 процентного пункта по Macro-F1. Наибольшая разница наблюдалась в Services (77,27% и 70,21%). Две переписки из `val` также встречаются в полном `train`. При их исключении из оценки Macro-F1 ruBert-large меняется с 86,058% до 86,055%. В выборке из 1 000 диалогов этих пересечений нет.

## Dropout в BaseTripleMerge

Dropout 0,1 применялся к эмбеддингам, механизму внимания, MLP и слою предсказания границ. В [контрольном запуске](checkpoints/rumodernbert_base_triple_merge_1000_3_dropout_00.ipynb) без dropout использовались те же начальные веса, порядок батчей и расписание скорости обучения на три эпохи. Разрыв в Macro-F1 между `train` и `val` сократился с 18,95 до 7,14 процентного пункта. На `val` число точных ответов уменьшилось на 28, а Macro-F1 снизилась на 1,49 процентного пункта.

Оба запуска прошли в BF16. Для проверки [ноутбука Colab](colab.ipynb) обучение с dropout 0,1 было повторено в FP16 на локальной RTX 3070. Веса обновились на всех 150 шагах. На третьей эпохе модель достигла 75,33% Macro-F1 и 90,83% accuracy. В [запуске на T4](https://colab.research.google.com/drive/1R7fSKrahix1s61-6wdvE-QQU9ZnsyIKB?usp=sharing) на 1 000 диалогах веса также обновились на всех 150 шагах. На третьей эпохе модель достигла Macro-F1 74,47% и accuracy 91,25% при loss 0,2420.

На тех же 1 000 диалогах BaseTripleMerge с dropout 0,1 прошла новый цикл обучения из 10 эпох. По сравнению с [запуском без dropout](checkpoints/rumodernbert_base_triple_merge_1000_10.ipynb) модель дала на один точный ответ больше, а Macro-F1 выросла на 0,92 процентного пункта. Больше всего выросла F1 в Services (с 60,00% до 65,35%). Лучшей оказалась седьмая эпоха. К десятой эпохе Macro-F1 на `train` выросла с 95,43% до 96,85%, а на `val` снизилась с 80,36% до 79,80%.

## BaseTripleMerge на полном train

В [Colab на T4](https://colab.research.google.com/drive/1R7fSKrahix1s61-6wdvE-QQU9ZnsyIKB?usp=sharing#scrollTo=w9WxZNYMXyzY) сравнивались два значения dropout (0 и 0,1) в FP16. В обоих запусках использовались [полные train и val](colab_full_data.zip). С dropout Macro-F1 оказалась выше на 0,48 процентного пункта. В Realty F1 выросла с 88,25% до 90,91%, в Services снизилась с 78,26% до 76,60%.

Первый запуск с dropout 0,1 прервался из-за неконечных оценок в FP16. Повторный запуск начался с исходных весов. Один батч потребовал повторного расчёта в FP32. В [истории двух запусков](checkpoints/rumodernbert_base_triple_merge_full_t4_history.csv) зафиксировано по 4 810 обновлений весов. После загрузки лучших весов результаты обеих моделей совпали с исходными на всех 3 621 диалогах. Архивы весов T4 были сохранены во временной папке Colab.

В локальном эксперименте [название категории добавлялось в начало каждого окна](checkpoints/rumodernbert_base_triple_merge_full_vertical.ipynb). Порядок батчей и параметры обучения совпадали с [запуском без категории](checkpoints/rumodernbert_base_triple_merge_full.ipynb). Обучение длилось три эпохи в BF16 при dropout 0. На лучшей эпохе F1 в Realty выросла с 87,90% до 89,46%, а в Services снизилась с 77,27% до 75,00%. Macro-F1 снизилась на 0,25 процентного пункта. После исключения двух повторяющихся переписок разница сохранилась.

В [следующем запуске](checkpoints/rumodernbert_base_triple_merge_full_weighted.ipynb) использовался исходный текст диалога. Относительный вес примеров с ценой в Services увеличился в 1,74 раза, а в Realty он вырос в 1,125 раза. В Services модель пропустила 11 цен вместо 10 и предсказала 7 лишних цен вместо 4. F1 снизилась до 71,11%.

В варианте с [классификатором наличия цены](checkpoints/rumodernbert_base_triple_merge_full_multitask.ipynb) все примеры снова имели одинаковый вес. Модель дала на 16 точных ответов больше. В Services число точно извлечённых цен осталось равным 34, а общее число предсказанных цен составило 44 вместо 41. При сравнении loss с другими моделями следует учитывать дополнительную ошибку классификации.

В [ансамбле четырёх вариантов](checkpoints/rumodernbert_base_triple_merge_full_ensemble.ipynb) с seed 42 оценки начала и конца фрагмента усреднялись до выбора ответа. Ансамбль достиг 87,51% Macro-F1 и 96,77% accuracy. В Services сохранились все прежние ошибки и добавились четыре новых.

## Повторные запуски на RTX 3070

Исходный эксперимент без dropout повторялся с [seed 123](checkpoints/rumodernbert_base_triple_merge_full_seed123.ipynb) и [seed 777](checkpoints/rumodernbert_base_triple_merge_full_seed777.ipynb). Средняя Macro-F1 трёх запусков составила 88,85%. Лучший результат показала модель с seed 123. В Services число точно извлечённых цен выросло с 34 до 41 из 47, хотя на всей `val` точных ответов стало на 11 меньше, чем с seed 42.

При [усреднении оценок трёх моделей](checkpoints/rumodernbert_base_triple_merge_full_seeds.ipynb) ансамбль достиг 88,40% Macro-F1 и 96,47% accuracy. Для оценки разброса использовались 10 000 парных бутстрэп-выборок с сохранением долей категорий. Центральный 95%-й интервал разницы Macro-F1 между запусками с seed 123 и 42 составил от -1,13 до +3,78 процентного пункта. Интервал включает ноль, поэтому данные не подтверждают устойчивого преимущества seed 123. Эпохи выбирались на той же выборке `val`.

## Проверка энкодеров на всей val

В голосовании участвовали BaseTripleMerge, RuBERT и ruBert-large, обученные на всём `train`. Итоговый ответ определялся большинством голосов. Если все три ответа различались, использовался прогноз BaseTripleMerge. Голосование исправило 31 ошибку и добавило 32. Macro-F1 снизилась с 88,32% до 87,57%.

Для BaseTripleMerge порог выбора цены вместо `NONE` подбирался отдельно по каждой категории. Максимум на самой `val` составил 88,72%. Это оценка предела такой настройки для текущих весов. В Services модель пропустила 10 цен, предсказала 4 лишние цены и выбрала 3 неверных фрагмента. В 7 из 10 пропусков лучший фрагмент совпал с эталоном, но модель предпочла `NONE`.

## Сравнение с few-shot на первых 760 диалогах val

На первых 10 диалогах `val` Qwen дала 9 точных ответов. Более длинный запуск был остановлен после обработки 760 из 3 621 диалога. На этой части выборки Qwen точно извлекла 180 цен и правильно вернула `NONE` 397 раз. Для сравнения использовались ответы ruBert-large на тех же строках. Лучшая эпоха для ruBert-large выбиралась по всей `val`.

| Модель | Accuracy | Macro-F1 | Precision | Recall | Micro-F1 |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507, few-shot | 75,92% | 54,36% | 59,41% | 62,28% | 60,81% |
| ruBert-large, весь train | 95,53% | 81,39% | 90,85% | 92,73% | 91,78% |
