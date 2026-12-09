# Проверки core-v2

9 декабря 2026 года, Asia/Qyzylorda. Исполнитель инженерных проверок — Codex по запросу пользователя. Независимая проверка командой открыта.

| Проверки | Результат | Основание |
| --- | --- | --- |
| T01–T03 | TECH PASS | Полный split 45 000/5 000 прочитан из каталога без test. Хеши и непересечение проверены. Парные элементы совпали при смене порядка и числа workers. У LOCO исключённое семейство отсутствует, вес искажений равен 0,50. |
| T04–T05 | TECH PASS | Identity дала те же logits и признаки, что CompactCNN. Градиент дошёл в encoder после обновления FiLM и напрямую через активные auxiliary heads. Проверены пустые маски, нулевые λ и численные примеры. |
| T06 | TECH PASS | При resume совпали веса, scheduler, optimizer moments и torch RNG. Adaptive CNN достигла 96,875% на 64 train изображениях после 35 updates. Завершились восемь GPU-пилотов. [Overfit](../../report/core_v2/manifests/overfit64.json) · [Пилоты](../../report/core_v2/tables/pilot_budget.csv) |
| T07–T08 | TECH PASS | Dry-run выдал 51 run ID и 816 строк оценки. Отдельный набор evaluator дал 5 passed. Он включает экспорт 10 000 синтетических ID и возобновление оценки всех 16 условий из чекпоинта на синтетическом split. Дубликаты, пропуски, несовпадение входов и повреждение метрик отклоняются. Проверены парные разницы и sample SD. |
| T09 | TECH PASS | Полный pytest до добавления отдельной проверки покрытия 10 000 ID дал 1 070 passed и 20 opt-in skips. Набор с CUDA-флагами дал 5 passed. |
| T10 | Открыт | Синтетический replay проверил сводку и выгрузку расхождений по исходным ID. Для независимого запуска нужны утверждённые M01 и Full, чистое окружение и второй участник. [Порядок проверки](REPRODUCIBILITY.md#независимая-проверка-t10) |

Основные команды запуска из корня репозитория приведены в [руководстве](REPRODUCIBILITY.md). Дополнительно выполнены следующие проверки.

```powershell
$v2Python = '.\.venv\Scripts\python.exe'
& $v2Python -m pytest tests -q -rs --basetemp=tmp/pytest-core-v2
$env:RUN_CORR_CUDA = '1'
$env:RUN_MODEL_CUDA = '1'
& $v2Python -m pytest -q tests/test_corruptions_cuda.py tests/test_policy_cuda.py tests/test_models_devices.py
& $v2Python -m pytest -q tests/test_evaluate_v2.py
& $v2Python -m scripts.analyze_f02
& $v2Python -m scripts.probe_f02
git diff --check
```

Финальный test core-v2 оставлен за согласованной серией. Расширения CIFAR-10-C, AugMix и калибровка ждут бюджета после P0.

После добавления выгрузки T10 команда `python -m pytest -q tests/test_evaluate_v2.py tests/test_evaluation.py tests/test_metrics.py` дала 80 passed. Синтетический тест проверил разные хеши входов, targets и labels, logits за допуском и пустой CSV при полном совпадении.

После добавления панелей F-02 тот же набор дал 81 passed. Для v2 проверены хеш реконструированного примера, отклонение изменённой сводки и отказ CLI без согласования. Панели v1 сверены с CPU replay. Шесть PNG покрывают 96 примеров из 24 групп. Повторная генерация сохранила байты трёх опубликованных CSV и обзорного PNG.

После добавления упаковки чекпоинтов команда `python -m pytest -q tests/test_package_v2.py tests/test_train_v2.py tests/test_evaluate_v2.py` дала 12 passed. Реальные восемь пилотов восстановлены из ZIP с проверкой хешей 40 файлов. `scripts.run_v2 --verify-only` подтвердил 8 из 8 прогона в восстановленном каталоге. [Команды упаковки](REPRODUCIBILITY.md#передача-артефактов) · [SHA-256 ZIP](../../report/core_v2/manifests/pilot_transfer.json)

После расширения проверки завершённых прогонов команда `python -m pytest -q tests/test_train_v2.py tests/test_checkpoints.py tests/test_package_v2.py tests/test_evaluate_v2.py` дала 18 passed. Синтетическая 100-эпоховая история проверила 35 200 обновлений, исключение noise из LOCO-N и выбор более ранней эпохи при равных accuracy и loss. Восемь восстановленных пилотов повторно прошли `--verify-only`: по 45 000 train, 5 000 validation и 352 обновления. Вычисленный LR проверен против PyTorch CosineAnnealingLR на всех 100 шагах.

После добавления сравнительных таблиц F-03 команда `python -m pytest -q tests/test_evaluate_v2.py tests/test_evaluation.py tests/test_metrics.py` дала 82 passed. Загрузчик исторических CSV вывел предупреждения о будущем удалении параметра Pandas `float_precision`. Режим `--historical-f03` воспроизвёл все три опубликованных парных разрыва v1 и выборочное SD. Синтетический тест v2 проверил знаменатель по полным парам, а синтетический график проверен визуально. [Таблицы и кривые F-03](REPRODUCIBILITY.md#сравнение-бюджетов-для-f-03)

На коммите `7dfe184` команда `python -m pytest tests -q -rs --basetemp=tmp/pytest-final-core-v2` дала 1 079 passed, 20 opt-in skips и 12 предупреждений Pandas от загрузчика v1. Отдельный запуск с CUDA-флагами для `test_corruptions_cuda.py`, `test_policy_cuda.py` и `test_models_devices.py` дал 5 passed. Проверка полной очереди с `--device cuda --verify-only` подтвердила 51 конфиг и 816 условий оценки и завершилась с кодом 2 на отсутствующем согласовании. Официальные чекпоинты core-v2 ещё не созданы.

## Исторический CPU replay

Повторная оценка архивных v1 checkpoint выполнялась отдельно для Clean и Robust seed 42 с `OMP_NUM_THREADS=1` и `MKL_NUM_THREADS=1`. SHA-256 checkpoint и новых NPZ, а также идентификаторы среды приведены в CSV. Код evaluator был зафиксирован в `2043fef`. Локальные NPZ лежат в `tmp/v2-f02-replay/predictions/`. [Сверка новых и опубликованных хешей](../../report/core_v2/tables/f02_v1_replay.csv)

```powershell
& $v2Python -m src.evaluate --checkpoint outputs/checkpoints/core-v1/core-v1-clean_cnn-s42-20abe0df/best.pt --config outputs/checkpoints/core-v1/core-v1-clean_cnn-s42-20abe0df/config_resolved.yaml --output-dir tmp/v2-f02-replay --device cpu --resume
& $v2Python -m src.evaluate --checkpoint outputs/checkpoints/core-v1/core-v1-robust_cnn-s42-52bf0744/best.pt --config outputs/checkpoints/core-v1/core-v1-robust_cnn-s42-52bf0744/config_resolved.yaml --output-dir tmp/v2-f02-replay --device cpu --resume
& $v2Python -m scripts.analyze_f02 --replay-root tmp/v2-f02-replay --figures
```
