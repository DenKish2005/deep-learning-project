# RobustNet V2

## Результат инженерного этапа

Adaptive CNN адаптирует признаки по raw RGB. Главный вопрос эксперимента — улучшает ли этот подход распознавание на семействе искажений, исключённом из обучения. Реализация прошла проверки парных данных, модуляции, loss, восстановления чекпоинтов и пересчёта метрик. На RTX 3060 Laptop проведены восемь пилотов по одной эпохе. Для ответа на главный вопрос команда должна утвердить длинную серию. [Чеклист](../../docs/v2/IMPLEMENTATION_CHECKLIST.md) · [Протокол](../../docs/v2/PROTOCOL.md) · [Слайды](defense_draft.pptx)

## Метод

Используются канонические 45 000 train и 5 000 validation CIFAR-10 и статистики нормализации из train. Две views каждого train ID проходят одну геометрию. Corruption применяется к raw RGB перед нормализацией. В LOCO вероятность clean равна 0,50. Оставшийся вес распределяется между виденными семействами. Validation для выбора checkpoint всегда чистая. [Протокол](../../docs/v2/PROTOCOL.md)

```mermaid
flowchart LR
    X["Raw RGB"] --> E["Degradation encoder"]
    X --> N["Train-only normalization"]
    N --> B1["CompactCNN block 1"]
    B1 --> F1["FiLM 1"]
    F1 --> B2["CompactCNN block 2"]
    B2 --> F2["FiLM 2"]
    F2 --> B3["CompactCNN block 3"]
    B3 --> F["GAP features"]
    F --> C["Object logits"]
    E --> F1
    E --> F2
    E --> A["Event and severity logits"]
    F --> L["Paired consistency loss"]
    A --> M["Event CE and masked severity CE"]
    C --> K["Paired class CE"]
```

Модуляция применяется после pooling первых двух блоков CompactCNN. Нулевая инициализация последних Linear даёт identity на старте. Class CE усредняется по обоим views. Consistency и severity усредняются по искажённым парам. Сопоставимые парные режимы используют общий BatchNorm в одном forward и одинаковую инициализацию backbone. Вклад проекта — реализация и проверка сочетания известных методов. FiLM задаёт условное affine-преобразование признаков. AugMix служит отдельным кандидатом на контроль с consistency на предсказаниях. [FiLM](https://arxiv.org/abs/1709.07871) · [AugMix](https://arxiv.org/abs/1912.02781)

## Бюджет

На пилотах использованы seed 42, по одной полной эпохе на вариант и 352 optimizer updates. Peak VRAM — память, выделенная PyTorch. MACs считаются для Conv2d и Linear на одном входе 32×32.

| Вариант | Параметры | MACs на изображение | Секунд на эпоху | Peak VRAM, МиБ | Clean validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| M01 Clean | 288 746 | 38 634 752 | 32,75 | 258,4 | 50,28% |
| M02 Robust | 288 746 | 38 634 752 | 77,73 | 261,8 | 55,62% |
| M03 Robust-paired CE | 288 746 | 38 634 752 | 82,58 | 432,9 | 55,60% |
| M04 Wider paired CE | 306 976 | 41 058 600 | 68,01 | 500,8 | 55,84% |
| M08 Full | 310 865 | 40 273 376 | 70,34 | 510,3 | 56,84% |

Ширина 33 у M04 дала на 1,25% меньше параметров и на 1,95% больше MACs, чем у Full. Парные модели обрабатывают два изображения на train ID. Единственный seed и одна эпоха годятся для проверки пайплайна и планирования бюджета. [Все восемь пилотов](tables/pilot_budget.csv) · [Манифесты и хеши весов](manifests/pilots.json)

| Сценарий | Обучения | Строки оценки | Оценка обучения | Оценка времени evaluator |
| --- | ---: | ---: | ---: | ---: |
| Полная P0 | 51 | 816 | 100,61 GPU-ч | 2,31 ч |
| Очередь с первичным LOCO и F-03 | 24 | 384 | 47,44 GPU-ч | 1,09 ч |

Проекция переносит длительность одной эпохи на весь запуск. Для LOCO используется время соответствующего режима с полной политикой. Скорость evaluator измерена с batch 256 на 512 фиксированных validation ID. Для Full получено 1 383 изображений/с на clean, 1 087 на noise s3, 502 на blur s3 и 1 376 на darkening s3. Стоимость записи NPZ, агрегации, повторных запусков и независимого replay требуется добавить к оценке. [Смета по запускам](tables/queue_budget.csv) · [Скорость по условиям](tables/evaluation_throughput.csv) · [51 конфиг](manifests/full-p0_plan.json) · [24 конфига](manifests/reduced-p0_plan.json)

Очередь из 24 запусков сохраняет M01/M02 и все девять пар Full/Robust-paired CE для первичного endpoint. Из неё исключены девять LOCO Robust single-view и все M03–M08 с полной политикой. Она оставляет открытыми сравнение Full с LOCO Robust single-view, ablations, контроль ёмкости и clean gap Full − Robust-100 при полной политике. Команда пока не утвердила ни одну очередь. [D01–D05](../../docs/v2/DECISIONS.md)

## F-02 на исторических весах

| Семейство | Baseline | Запас до 100%, п. п. | Прирост, п. п. | Снижение ошибок |
| --- | ---: | ---: | ---: | ---: |
| Noise | 39,77% | 60,23 | +34,20 | 56,8% |
| Blur | 44,48% | 55,52 | +29,28 | 52,7% |
| Darkening | 82,66% | 17,34 | +2,27 | 13,1% |

Для darkening исходный запас до 100% был меньше. После деления на headroom выигрыш от noise всё ещё выше. На 1 024 validation ID отношение высокой к низкой спектральной энергии у noise s5 выросло с 0,076 до 0,567, у blur s5 упало до 0,000006, у darkening s5 осталось 0,076 при снижении DC. После sham accuracy осталась прежней. На noise s5 low-pass изменил accuracy Clean на +19,73 п. п., Robust на −4,98 п. п. Коррекция яркости на darkening s5 дала +12,60 и +7,13 п. п. соответственно. Эффекты относятся к этим фильтрам и историческим весам. Разная сила искажений, один split и один seed в probe ограничивают интерпретацию. [Headroom по seed](tables/f02_v1_headroom.csv) · [График и контрольные вмешательства](figures/f02_fft_controls.png) · [FFT](tables/f02_fft_summary.csv) · [Радиальный спектр](tables/f02_radial_fft.csv) · [Вмешательства](tables/f02_interventions.csv) · [Манифест](manifests/f02_probe.json) · [Yin et al.](https://proceedings.neurips.cc/paper/2019/hash/b05b57f6add810d3b7490866d74c0053-Abstract.html)

На CPU повторно оценены Clean и Robust seed 42, по 16 условий. Из 32 строк с историей совпали 22 хеша входов и 15 счётчиков верных ответов. Все 32 новых NPZ отличаются по SHA-256 от опубликованных хешей. Исходные NPZ отсутствуют, поэтому сравнение logits по ID с ними остаётся открытым. Внутри нового прогона входы Clean и Robust совпали. Из него выбраны 96 примеров для шести условий с уровнями 3 и 5. По каждой из четырёх групп выбраны четыре наименьших исходных ID. [Аудит CPU replay](tables/f02_v1_replay.csv) · [ID, метки и logits примеров](tables/f02_v1_examples.csv) · [Краткий обзор s5](figures/f02_v1_examples.png)

| Искажение | Панели v1 с исходными и изменёнными изображениями |
| --- | --- |
| Шум | [s3](figures/f02_v1_pairs/gaussian_noise-s3.png) · [s5](figures/f02_v1_pairs/gaussian_noise-s5.png) |
| Размытие | [s3](figures/f02_v1_pairs/gaussian_blur-s3.png) · [s5](figures/f02_v1_pairs/gaussian_blur-s5.png) |
| Затемнение | [s3](figures/f02_v1_pairs/brightness-s3.png) · [s5](figures/f02_v1_pairs/brightness-s5.png) |

## Замечания преподавателя

| ID | Свидетельство | Что ещё требуется |
| --- | --- | --- |
| F-01 | Три политики LOCO, аудит вероятностей и подготовленный парный evaluator | Утверждённые checkpoint, средние по severity 1–5 и парные разницы по seed. [Агрегатор](../../scripts/aggregate_v2.py) |
| F-02 | Исторический headroom, парные примеры Clean/Robust v1 и validation probe с контролями | Парный разбор с утверждённым Full. [План](../../docs/v2/ERROR_ANALYSIS.md) |
| F-03 | Исторический clean gap −0,57 п. п. после 40 эпох | Новые M01/M02 по 100 эпох, выбранные эпохи и clean gap. [Исторические кривые](../core_v1/figures/core-training-validation.png) |

До сдачи предстоит подтвердить рубрику, срок, GPU-бюджет, роли и правила использования ИИ. После оценки отдельный участник сверяет исходные ID, targets и хеши входов, сравнивает предсказания и logits, а затем открывает отчёт и слайды на другом устройстве. [Воспроизведение](../../docs/v2/REPRODUCIBILITY.md) · [Решения](../../docs/v2/DECISIONS.md)

[Манифест публикации и SHA-256](manifests/publication.json)

Восемь пилотных прогонов собраны в локальный ZIP и повторно восстановлены. Проверены 40 файлов, включая выбранные веса и состояния возобновления. [Запись проверки и SHA-256 архива](manifests/pilot_transfer.json) · [Команды передачи](../../docs/v2/REPRODUCIBILITY.md#передача-артефактов)
