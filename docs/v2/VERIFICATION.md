# Проверки core-v2

9 декабря 2026 года, Asia/Qyzylorda. Исполнитель инженерных проверок — Codex по запросу пользователя. Независимая проверка командой открыта.

| Проверки | Результат | Основание |
| --- | --- | --- |
| T01–T03 | TECH PASS | Полный split 45 000/5 000 прочитан из каталога без test. Хеши и непересечение проверены. Парные элементы совпали при смене порядка и числа workers. У LOCO исключённое семейство отсутствует, вес искажений равен 0,50. |
| T04–T05 | TECH PASS | Identity дала те же logits и признаки, что CompactCNN. Градиент дошёл в encoder после обновления FiLM и напрямую через активные auxiliary heads. Проверены пустые маски, нулевые λ и численные примеры. |
| T06 | TECH PASS | При resume совпали веса, scheduler, optimizer moments и torch RNG. Adaptive CNN достигла 96,875% на 64 train изображениях после 35 updates. Завершились восемь GPU-пилотов. [Overfit](../../report/core_v2/manifests/overfit64.json) · [Пилоты](../../report/core_v2/tables/pilot_budget.csv) |
| T07–T08 | TECH PASS | Dry-run выдал 51 run ID и 816 строк оценки. Отдельный набор evaluator дал 5 passed. Он включает экспорт 10 000 синтетических ID и возобновление оценки всех 16 условий из чекпоинта на синтетическом split. Дубликаты, пропуски, несовпадение входов и повреждение метрик отклоняются. Проверены парные разницы и sample SD. |
| T09 | TECH PASS | Полный pytest до добавления отдельной проверки покрытия 10 000 ID дал 1 070 passed и 20 opt-in skips. Набор с CUDA-флагами дал 5 passed. |
| T10 | Открыт | Нужны утверждённые M01 и Full, чистое окружение и независимый участник. [Порядок проверки](REPRODUCIBILITY.md#независимая-проверка-t10) |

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
