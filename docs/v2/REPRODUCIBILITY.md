# Воспроизведение core-v2

Из корня репозитория используйте окружение из [requirements-lock.txt](../../requirements-lock.txt). Сначала загрузите CIFAR-10 по [инструкции v1](../REPRODUCIBILITY.md). Core-v2 использует сохранённый split из v1 и проверяет SHA-256 файлов исходной train-части, split, его манифеста и статистик нормализации. Тренировочный загрузчик работает без `test_batch`.

## Пилоты и бюджет

```powershell
$v2Python = '.\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& $v2Python -m scripts.run_v2 --dry-run --device cuda
& $v2Python -m scripts.run_v2 --pilot-epochs 1 --variants M01 M02 M03 M04 M05 M06 M07 M08 --device cuda --root outputs/checkpoints/core-v2/pilots --export-plan tmp/v2-pilot/plan.json
& $v2Python -m scripts.diagnose_v2 --device cpu --output tmp/v2-diagnostic/overfit64.json
& $v2Python -m scripts.diagnose_v2 --device cuda --benchmark-root outputs/checkpoints/core-v2/pilots --output tmp/v2-diagnostic/validation_benchmark.json
& $v2Python -m scripts.budget_v2 --pilot-root outputs/checkpoints/core-v2/pilots --benchmark tmp/v2-diagnostic/validation_benchmark.json --report tmp/v2-budget
```

Пилоты используют train/validation. В опубликованный пакет входят таблицы и хеши checkpoint. Параметры запуска хранятся в [манифесте пилотов](../../report/core_v2/manifests/pilots.json). Повторная очередь проверяет завершённые прогоны и продолжает начатые по `last.pt`. Для возобновления сохраняйте исходный checkout, его состояние и окружение. `last.pt` хранит состояния модели, optimizer, scheduler и RNG, историю и копию выбранных весов.

## После согласования команды

В approval JSON сохраните поля `schema_version: 1`, `date` в ISO-формате, `lead` и `reviewer` с разными именами, `decision` со ссылкой на решение команды, `protocol_sha256` для согласованного файла `docs/v2/PROTOCOL.md`, `scope` со значением `full-p0` или `reduced-p0` и словарь `runs` вида run ID → полный `config_sha256`. Возьмите digest каждого выбранного конфига из [плана](../../report/core_v2/manifests/full-p0_plan.json). Для сокращённого плана передайте одинаковый список вариантов в `--dry-run`, обучении и проверке очереди. В [D05](DECISIONS.md) запишите выпавшие сравнения.

```powershell
& $v2Python -m scripts.run_v2 --device cuda --approval docs/v2/approval.json
& $v2Python -m scripts.run_v2 --device cuda --approval docs/v2/approval.json --verify-only
& $v2Python -m src.evaluate_v2 --training-root outputs/checkpoints/core-v2 --approval docs/v2/approval.json --device cuda
& $v2Python -m scripts.aggregate_v2 --approval docs/v2/approval.json
```

При `--verify-only` очередь сверяет SHA-256 согласования для каждого прогона. Проверка сопоставляет размеры частей, число обновлений в истории и состоянии AdamW, cosine schedule и счётчики событий с конфигом. Она заново выбирает лучшую эпоху по clean validation accuracy, loss и номеру эпохи, затем сверяет веса `best.pt` и строки `history.csv` с `last.pt`.

Evaluator проверяет утверждённые манифесты и веса, затем открывает test и сохраняет 16 условий на каждый checkpoint. Каждое условие содержит отсортированные IDs, targets, logits и SHA-256 raw и normalized входов по ID. Агрегатор пересчитывает accuracy, Macro-F1 и confusion matrix и проверяет совпадение входов между моделями. Архив для команды должен содержать `best.pt`, `last.pt`, `history.csv`, `intent.json`, `run_manifest.json` и полный каталог оценки с манифестом. Запишите ссылку и SHA-256 архива при передаче команде.

## Сравнение бюджетов для F-03

```powershell
& $v2Python -m scripts.aggregate_v2 --historical-f03 --output report/core_v2/tables
```

Исторический режим сверяет архивы v1 и сохраняет только таблицы с префиксом `f03_v1_`. После утверждённой оценки обычный агрегатор выводит обе версии в `f03_clean_gap_by_seed.csv` и `f03_clean_gap_summary.csv`. Разрыв вычисляется как Robust − Clean в п. п. внутри одного seed и бюджета. В среднее и выборочное SD входят только полные пары.

Кривые v1 на 40 эпох сохранены отдельно. Для M01 и M02 на 100 эпох обычный агрегатор строит `figures/validation_100_epochs.png` с train и clean validation для каждого seed и отмечает выбранные эпохи. Train accuracy M02 измеряется на аугментированных данных. [Кривые v1](../../report/core_v1/figures/core-training-validation.png)

## Передача артефактов

`scripts.package_v2` собирает ZIP только из файлов завершённых запусков, проверяет SHA-256 каждого файла и сохраняет внутри манифест. При восстановлении команда повторно проверяет манифесты и загружает оба checkpoint. Для независимого запуска берите нужный каталог из `checkpoints/<run-id>/` внутри восстановленного пакета.

```powershell
& $v2Python -m scripts.package_v2 create tmp/v2-transfer/pilots.zip --pilots --training-root outputs/checkpoints/core-v2/pilots
$pilotSha = (Get-FileHash -Algorithm SHA256 tmp/v2-transfer/pilots.zip).Hash
& $v2Python -m scripts.package_v2 verify tmp/v2-transfer/pilots.zip --sha256 $pilotSha --restore tmp/v2-transfer/restored
```

После завершения утверждённой серии `--approval` связывает ZIP с решением команды. `--evaluation-root` включает 16 сохранённых оценок каждого выбранного прогона. Для пакета только с нужными моделями передайте повторяемый `--run-id`. Получатель сверяет хеш ZIP с записью передачи и восстанавливает файлы в новый каталог.

```powershell
& $v2Python -m scripts.package_v2 create tmp/v2-transfer/core.zip --approval docs/v2/approval.json --evaluation-root outputs/predictions/core-v2
```

Локальная проверка восстановила восемь пилотов из `tmp/v2-transfer/pilots.zip`. В Git сохранены SHA-256 и список запусков. Путь к командному хранилищу остаётся открытым. [Запись проверки архива](../../report/core_v2/manifests/pilot_transfer.json)

## Независимая проверка T10

Участник, который не обучал проверяемые модели, берёт M01 и M08 seed 42 из архива, восстанавливает checkout в чистом окружении и сверяет хеши до запуска. В сокращённой очереди вместо M08 используется Full LOCO-N (L03) seed 42. Перед сравнением запишите backend, PyTorch, CUDA, batch size и допуски. Для предварительного плана ожидается совпадение targets, argmax и хешей входов. Допуски на logits составляют `atol=1e-5`, `rtol=1e-5`. Проверяющий подтверждает их до запуска. Отличия между backend могут изменить результат проверки.

```powershell
& $v2Python -m src.evaluate_v2 --run <run-directory> --approval docs/v2/approval.json --output-root tmp/v2-independent --device cuda
& $v2Python -m scripts.analyze_paired <original-eval-directory> <replayed-eval-directory> --replay --atol 1e-5 --rtol 1e-5 --output tmp/v2-independent/replay.csv --differences tmp/v2-independent/replay_by_id.csv
```

Сводка содержит SHA-256 checkpoint, идентификаторы обеих сред и счётчики по условиям. В `replay_by_id.csv` попадает каждый несовпавший исходный ID с хешами входов, targets, предсказаниями, номерами классов за допуском и максимальной разницей logits. При полном совпадении файл содержит только заголовок. Перенесите оба CSV, команду и запись backend в журнал приёмки. T10 ждёт утверждённых весов и подтверждения независимого участника.
