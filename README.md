# Единый пайплайн оценки возраста по голосу

Из фиксированного train (TIMIT, NNCES, AgeVoxCeleb) один раз выделяется validation: около 10% дикторов каждого корпуса с распределением по медианному возрасту. Все экстракторы используют одинаковые сохранённые списки. После каждой из 30 эпох рассчитываются validation MAE, RMSE, bias и CCC. Лучший checkpoint выбирается по среднему MAE трёх validation-корпусов и тестируется отдельно на TIMIT, NNCES, AgeVoxCeleb, SeniorTalk и VoiceBiometricAge.

## Параметры и результаты экспериментов

Все сравниваемые запуски: AdamW, loss `1−CCC`, weight decay `1e−4`, batch 32,
30 эпох, seed 42, моно 16 кГц, окна 4 с. Whisper, WavLM и ECAPA — одна GPU;
wav2vec2 и HuBERT — две GPU для экстрактора, общий batch остаётся 32. Разбиение —
`output/native/validation_seed42`; выбор checkpoint — минимальный validation macro MAE.
Признаки последнего слоя: Whisper tiny — 384, WavLM Base, wav2vec2 Base и HuBERT Base — 768; схема регрессии общая.

| Параметр | Whisper tiny без VAD / с VAD | WavLM Base без VAD (старый) | WavLM Base / wav2vec2 Base / HuBERT Base / ECAPA-TDNN с VAD |
|---|---|---|---|
| LR регрессии `--lr` | 1e−4 | 1e−4 | 1e−4 |
| LR экстрактора `--encoder-lr` | Общий 1e−4 | Общий 1e−4 | 1e−5 |
| Warmup `--warmup-epochs` | 0 | 0 | 1 эпоха |
| Норма градиента `--grad-clip` | Без ограничения | Без ограничения | 1,0 |
| Scheduler | Cosine по эпохам | Cosine по эпохам | Линейный warmup, затем cosine по шагам |
| Дообучение экстрактора | Все слои | Все слои | Все слои |

У ECAPA `--workers 0`, у остальных завершённых запусков с VAD — 4.
Число GPU и workers отличается; общий batch остаётся 32.

**Ограничение сравнения:** Whisper с VAD обучен с другим режимом оптимизации:
единый LR 1e−4, без warmup и clipping, cosine по эпохам. Остальные четыре
экстрактора с VAD используют LR регрессии 1e−4 / экстрактора 1e−5, warmup 1,
clipping 1 и cosine по шагам. Поэтому текущая таблица сравнивает экстракторы
вместе с их настройками обучения, а не изолированный эффект замены экстрактора.
Для сравнения при едином режиме оптимизации предлагается отдельный повторный
запуск Whisper с настройками остальных моделей, сохранив прежний результат.
Такой повтор пока не выполнен. Данные, VAD, окна, loss и критерий выбора весов
для всех запусков с VAD общие.

Без новых флагов поведение оптимизатора и scheduler сохраняется. При отдельном LR
`--lr` относится ко всей сети после экстрактора, `--encoder-lr` — ко всему экстрактору.
Warmup входит в 30 эпох: LR первой эпохи растёт с `целевой LR / число батчей`
до целевого, далее снижается. Clipping применяется к общей норме градиентов перед
шагом AdamW. Настройки записываются в `config.json`; `--resume` требует тех же значений.
Defaults новых параметров не добавляются в сигнатуру, чтобы читать старые checkpoint.

`history.json` также хранит среднюю/максимальную норму градиента **до clipping**,
число ограниченных шагов, среднее и стандартное отклонение train-прогнозов,
LR в начале эпохи и для следующего шага. В массивах LR сначала регрессия, затем
экстрактор; без отдельного LR — один элемент. Validation содержит `prediction_std`
по записям каждого корпуса. Это помогает заметить вырождение в постоянный прогноз.

### Итоговые MAE, годы

| Эксперимент | Лучшая эпоха | Val macro MAE | TIMIT | NNCES | AgeVoxCeleb | SeniorTalk | VoiceBio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper tiny, v1 без VAD | 29 | 4,60 | 5,07 | 0,96 | 7,96 | 34,12 | 9,80 |
| Whisper tiny, v2 с Brouhaha | 20 | 4,53 | 4,92 | 1,13 | 7,81 | 27,78 | 9,57 |
| WavLM Base, v1 без VAD | 2 | 5,19 | 5,42 | 2,27 | 8,04 | 36,79 | 9,63 |
| WavLM Base, v2 с Brouhaha | 8 | 3,75 | 4,26 | 0,91 | 6,84 | 28,20 | 7,64 |
| wav2vec2 Base, v2 с Brouhaha | 12 | 3,91 | 4,18 | 0,85 | 6,96 | 27,11 | 7,70 |
| HuBERT Base, v2 с Brouhaha | 27 | 3,92 | 4,24 | 0,87 | 7,08 | 28,40 | 8,15 |
| ECAPA-TDNN, v2 с Brouhaha | 6 | 4,14 | 4,67 | 1,50 | 6,68 | 29,00 | 7,98 |

Источники — `metrics.json`, `selection.json` и `config.json` в `output/native/runs/`:
`whisper_tiny_adamw_val_seed42`, `whisper_tiny_brouhaha_seed42`,
`wavlm_base_adamw_val_seed42`, `wavlm_base_brouhaha_warmup1_seed42`,
`wav2vec2_base_brouhaha_warmup1_gpu12_seed42`,
`hubert_base_brouhaha_warmup1_gpu12_seed42`,
`ecapa_tdnn_brouhaha_warmup1_seed42`.
Полные RMSE, bias и MAE по дикторам приведены в `metrics.json`.
ECAPA завершила 30 эпох и пять тестов с кодом 0; выбран checkpoint 6-й эпохи
(validation macro MAE 4,1423). При интерпретации AgeVoxCeleb учитывайте
пересечение дикторов с предобучением ECAPA на VoxCeleb (подробнее в разделе ECAPA).
HuBERT завершил 30 эпох и все пять тестов с кодом 0; выбран checkpoint 27-й эпохи
(validation macro MAE 3,9200). На 30-й эпохе train loss — 0,01405, validation MAE —
3,9246. После примерно 12 эпох validation вышла на плато: улучшение лучшего MAE
с 3,9207 до 3,9200 практически отсутствует, устойчивого ухудшения к концу нет.
Лог: `logs/hubert_base-brouhaha-30ep-warmup1-gpu12.log`.
Whisper с VAD завершён за 13 ч 14 мин с подготовкой, validation и тестами.
Старый WavLM потерял способность учиться на 6-й эпохе; в таблице результаты лучшей,
2-й эпохи. WavLM с Brouhaha завершил 30 эпох и пять тестов на чекпойнте 8-й эпохи.
wav2vec2 завершил 30 эпох и пять тестов с кодом 0; выбран checkpoint 12-й эпохи.
Полное время wav2vec2 по `timing.json` — 28 ч 20 мин 32 с, включая подготовку,
validation и тесты; завершение 25.11.2026 в 19:37 UTC. Train loss снизился с 0,3196
до 0,0141; лучший validation macro MAE 3,9128, на 30-й эпохе — 4,0770.
Срыва в постоянный прогноз не наблюдалось; после лучшей эпохи validation не улучшилась.
Это один запуск на seed 42, поэтому небольшие различия между моделями не являются
оценкой статистической значимости.

v1: центральное окно на validation/test, короткие записи дополняются нулями.
v2: Brouhaha 0,78, зацикливание и взвешенная оценка всей речи окнами.
Поэтому разница v1/v2 — эффект всего протокола, не одного VAD.
Покрытие тестов v2: TIMIT 100%, NNCES 99,93%, AgeVoxCeleb 99,93%,
SeniorTalk 97,87%, VoiceBio 100%. Метрики v2 относятся к записям с найденной речью.
У нового WavLM дополнительно меняются параметры оптимизации; это следует указывать
при сравнении экстракторов. Настройки выбираются по validation, не по тестам.

### Команды текущего протокола

Выполнять из корня проекта. `run_experiment.sh` использует `../nir_venv/bin/python`.
Для длительного обучения сначала войдите в tmux. Повторный эксперимент требует
нового имени папки и лога; завершённые результаты не перезаписывайте.

Whisper tiny — команда завершённого эксперимента, **повторно запускать не нужно**:

```bash
CUDA_VISIBLE_DEVICES=0 NIR_LOG_FILE=logs/whisper_tiny-brouhaha-30ep-20261119.log \
bash tools/run_experiment.sh whisper_tiny weights/tiny.pt \
  output/native/runs/whisper_tiny_brouhaha_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite \
  --epochs 30 --batch-size 32 --lr 1e-4 --weight-decay 1e-4 --seed 42
```

WavLM Base — **завершён 25.11.2026, GPU 0** (повторно не запускать):

```bash
CUDA_VISIBLE_DEVICES=0 NIR_LOG_FILE=logs/wavlm_base-brouhaha-30ep-warmup1-20261120.log \
bash tools/run_experiment.sh wavlm_base weights/wavlm_base.pth \
  output/native/runs/wavlm_base_brouhaha_warmup1_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite \
  --epochs 30 --batch-size 32 --lr 1e-4 --encoder-lr 1e-5 \
  --grad-clip 1.0 --warmup-epochs 1 --weight-decay 1e-4 --seed 42
```

wav2vec 2.0 Base с Brouhaha на GPU 1 и 2 — завершён, повторно запускать не нужно.
Используется официальный checkpoint
`WAV2VEC2_BASE` из torchaudio 2.4.1 с SHA-256
`1275f890a623b31b9915295dc01d5049c93dc6de8813406c16dfab9b6bd36056`.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
NIR_LOG_FILE=logs/wav2vec2_base-brouhaha-30ep-warmup1-gpu12-20261124.log \
bash tools/run_experiment.sh wav2vec2_base weights/wav2vec2_base.pth \
  output/native/runs/wav2vec2_base_brouhaha_warmup1_gpu12_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite \
  --epochs 30 --batch-size 32 --lr 1e-4 --encoder-lr 1e-5 \
  --grad-clip 1.0 --warmup-epochs 1 --weight-decay 1e-4 --seed 42 --parallel-encoder
```

`--parallel-encoder` делит общий батч между двумя GPU внутри экстрактора при
обучении. Регрессионная сеть, BatchNorm и CCC работают с полным батчем на первой
карте. Validation и test используют первую карту. Для `--resume` сохраняйте
флаг и порядок видимых GPU. `best.pt` можно загрузить для оценки на одной карте.

Для продолжения прерванного эксперимента добавьте `--resume` к исходной команде.
Чтобы сохранить прежний лог, задайте для продолжения другое `NIR_LOG_FILE`, например
`logs/wavlm_base-brouhaha-30ep-warmup1-resume1.log`.
Техническая проверка новых параметров: `python tests/test_training_options.py`.

### Официальные веса и HuBERT Base

`tools/download_weights.py` поддерживает все пять экстракторов. Обучение читает
локальные веса и ничего не скачивает. Для torchaudio и ECAPA загрузчик проверяет
SHA-256 и строго загружает параметры модели на CPU; Whisper использует штатную
проверку SHA-256 библиотеки. Существующий файл с неверной суммой не заменяется.

| `--extractor` | Официальный источник | Локальный файл |
|---|---|---|
| `whisper_tiny` | OpenAI Whisper `tiny`, multilingual | `weights/tiny.pt` |
| `wavlm_base` | torchaudio `WAVLM_BASE`, `wavlm_base.pth` | `weights/wavlm_base.pth` |
| `wav2vec2_base` | torchaudio `WAV2VEC2_BASE`, `wav2vec2_fairseq_base_ls960.pth` | `weights/wav2vec2_base.pth` |
| `hubert_base` | torchaudio `HUBERT_BASE`, `hubert_fairseq_base_ls960.pth` | `weights/hubert_base.pth` |
| `ecapa_tdnn` | SpeechBrain `spkrec-ecapa-voxceleb`, закреплённая ревизия ниже | `weights/ecapa_tdnn/embedding_model.ckpt` |

HuBERT — [Base, предобученный на LibriSpeech 960 часов](https://docs.pytorch.org/audio/2.4.0/generated/torchaudio.pipelines.HUBERT_BASE.html),
без дообучения на распознавание текста. Используется существующее окружение
`../nir_venv`, дополнительные зависимости не нужны. Настройки `hubert_base`
совпадают с bundle torchaudio 2.4.1: dropout projection/attention/output 0.1,
FF intermediate dropout 0, LayerDrop 0.05, без ASR-головы. Адаптер получает
`[B, 64000]` и возвращает последний покадровый выход `[B, 768, 199]`.
Brouhaha, случайная обрезка train, зацикливание и взвешенные окна validation/test
остаются в общем пайплайне. Все слои HuBERT дообучаются.

SHA-256 HuBERT, скачанного с официального сервера PyTorch и закреплённого в загрузчике:
`2809382725ea3b9b3d62c8e94168d7587923603cca5e05e50ed3fb65502c5b75`.
SHA-256 wav2vec2 сверена с `config.json` завершённого эксперимента;
добавление загрузчика сохраняет использованный checkpoint.

```bash
../nir_venv/bin/python tools/download_weights.py --extractor hubert_base
../nir_venv/bin/python tools/download_weights.py --extractor wav2vec2_base
```

Для остальных моделей подставьте их имя; ECAPA скачивается через
`.venv-ecapa/bin/python` для проверки SpeechBrain-архитектуры.

Техническая проверка HuBERT на свободной GPU (два шага, без сохранения эксперимента):

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
../nir_venv/bin/python tests/check_extractor.py \
  --extractor hubert_base --weights weights/hubert_base.pth \
  --vad-cache output/native/vad_brouhaha/speech.sqlite --batch-size 2
```

Проверка 27.11.2026: на CPU пройдены два шага общей сети на двух реальных
записях с Brouhaha; градиенты HuBERT ненулевые, форма `[2, 768, 199]`,
повторная оценка совпадает. Скорость и память полного батча на двух GPU пока
не измерены; эта проверка не является результатом обучения.

Тест читает `train.txt` и с seed 42 выбирает один батч записей с речью и
разными возрастами. Проверяются только выбранные кандидаты (не более
`max(100, 10 × batch_size)`), затем применяется общий `AgeDataset`. Ошибки
файлов и устаревший VAD-кэш не скрываются. Временный список автоматически
удаляется; сообщения `Preparation` показывают ход подготовки. Это техническая
выборка для проверки, не оценка качества модели на всём корпусе.

Общий тест также поддерживает `--parallel-encoder`: ровно две видимые GPU,
общий batch делится между экстракторами, а форма признаков проверяется после
сборки перед общей регрессией. ECAPA этот режим не поддерживает.
`--steps 5` выполняет пять обновлений на одном батче, выводит время каждого
шага и пиковую allocated/reserved память каждой карты. Среднее время после
первого шага не включает загрузку аудио и не оценивает полную эпоху.
Тест использует технический AdamW с LR 1e-4; это проверка градиентов и памяти,
а не воспроизведение scheduler полного эксперимента. Веса на диске не меняются.

Команда для ручной проверки на двух GPU (ещё не выполнена). Сначала найдите UUID
свободных карт через `nvidia-smi --query-gpu=index,uuid,memory.used --format=csv`
и замените оба значения ниже UUID физических GPU 1 и 2:

```bash
CUDA_VISIBLE_DEVICES=GPU-UUID-КАРТЫ-1,GPU-UUID-КАРТЫ-2 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
../nir_venv/bin/python tests/check_extractor.py \
  --extractor hubert_base --weights weights/hubert_base.pth \
  --vad-cache output/native/vad_brouhaha/speech.sqlite \
  --batch-size 32 --parallel-encoder --steps 5
```

Команда завершённого HuBERT-эксперимента на GPU 1 и 2 — **повторно запускать
не нужно**. Общий batch 32, workers 4.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
NIR_LOG_FILE=logs/hubert_base-brouhaha-30ep-warmup1-gpu12.log \
bash tools/run_experiment.sh hubert_base weights/hubert_base.pth \
  output/native/runs/hubert_base_brouhaha_warmup1_gpu12_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite \
  --epochs 30 --batch-size 32 --lr 1e-4 --encoder-lr 1e-5 \
  --grad-clip 1 --warmup-epochs 1 --weight-decay 1e-4 --seed 42 \
  --workers 4 --parallel-encoder
```

## Структура и этапы пайплайна

```text
app/
  prepare.py             # Проверка корпусов и подготовка рабочих списков
  prepare_vad.py         # Возобновляемый проход Brouhaha по всем записям
  vad.py                 # Адаптер Brouhaha и чтение кэша границ речи
  split_validation.py    # Фиксированное разделение train/validation по дикторам
  benchmark.py           # Формат списков и перенос путей
  audio_data.py          # Загрузка, обработка аудио и формирование батчей
  extractors/
    __init__.py          # Выбор экстрактора по имени
    whisper.py           # Адаптер Whisper tiny
    wavlm.py             # Адаптер WavLM Base
    wav2vec2.py           # Адаптер wav2vec2 Base
    hubert.py             # Адаптер HuBERT Base
    ecapa.py             # ECAPA: filterbank и покадровые признаки до pooling
  model.py               # Общая сеть оценки возраста после экстрактора
  train.py               # Loss, оптимизатор, обучение, checkpoint и resume
  evaluation.py          # Validation и отдельная оценка пяти тестов
  runtime.py             # Запись JSON и измерение времени
tests/
  test_speech_windows.py # Зацикливание, веса окон, пустая речь и многопоточность
  check_pipeline.py      # Проверка разбиения, обучения, тестов, resume и таймера
  test_training_options.py # LR, warmup, clipping и совместимость resume
  check_extractor.py     # Формы, градиенты и память выбранного экстрактора
tools/
  setup_vad.sh           # Отдельное окружение и фиксированные веса Brouhaha
  import_train.py        # Однократный импорт train из старого проекта
  download_weights.py   # Официальные веса выбранного экстрактора
  run_experiment.sh     # Общий запуск экстрактора с логом
  download_seniortalk.py # Получение SeniorTalk при отсутствии локальной копии
  pack.py                # Архив для передачи проекта
  run_whisper_validation.sh # Запуск Whisper на GPU 0 с сохранением лога
benchmark/               # Фиксированные исходные списки; не аудиофайлы
weights/                 # Предобученные веса
output/                  # Подготовленные списки и результаты экспериментов
logs/                    # Вывод запусков
Makefile                 # Команды подготовки, обучения, проверок и упаковки
README.md                # Структура, протокол и инструкции запуска
.env                     # Локальные пути к корпусам и номер GPU
env.example              # Образец конфигурации
Dockerfile, compose.yaml # Необязательный запуск через Docker
requirements*.txt        # Зависимости обучения и загрузчика данных
```

Последовательность работы:

1. `prepare.py` читает шесть фиксированных списков из `benchmark/`, проверяет аудио и сохраняет рабочие пути с аудитом. Повторять для каждого экстрактора не нужно.
2. `split_validation.py` один раз создаёт train и validation из трёх обучающих корпусов. Пять test остаются неизменными. Все модели используют один сохранённый каталог и одинаковые хеши списков.
3. Для протокола v2 `prepare_vad.py` один раз определяет речевые интервалы для train, validation и пяти test. `audio_data.py` подаёт моно 16 кГц, 4 секунды; специфичный препроцессинг выполняет адаптер в `extractors/`.
4. `model.py` соединяет экстрактор с общей сетью регрессии. Интерфейс адаптера: waveform `[B,T]` → признаки `[B,D,T′]`, атрибут `output_dim=D`.
5. `train.py` обучает 30 эпох: AdamW, lr=1e-4, weight_decay=1e-4, batch=32, seed=42, cosine scheduler, loss `1−CCC`. После каждой эпохи `evaluation.py` считает validation; лучший checkpoint выбирается по среднему MAE трёх корпусов.
6. Лучшая модель тестируется отдельно на пяти наборах. В новой папке эксперимента сохраняются конфигурация, история, checkpoint, метрики, предсказания и замеры времени.

Обучение, подготовка и проверка — отдельные действия. `tests/check_pipeline.py` запускает короткую техническую проверку на реальном аудио и GPU 0; это не научный эксперимент. Старые результаты при изменении структуры кода не пересчитываются.

Добавление экстрактора: новый модуль в `app/extractors/` и регистрация в `__init__.py`. Общую сеть, списки, loss, правила validation/test и параметры протокола сохраняем. Особенности входа и предобученного checkpoint документируем для каждой модели. Реализованы `whisper_tiny`, `wavlm_base`, `wav2vec2_base`, `hubert_base` и `ecapa_tdnn`. Выбор экстрактора и локальных весов задаётся через `--extractor` и `--weights`.

## Запуск на nid-sin-host8

Нужны Linux, Docker Engine с Compose v2 и NVIDIA Container Toolkit, make и системный python3 для однократного импорта. Нужны права на Docker и чтение корпусов. Все команды выполняются в папке с этим README. Распакуй проект рядом с workPipeline.

```bash
cp env.example .env
nvidia-smi
```

В примере уже указаны пути сервера Ивановой. Если карта 0 занята, укажи номер свободной карты в GPU_ID. Docker подключает только выбранную карту, внутри контейнера это cuda:0.

```bash
make build
make prepare
```

При первом запуске make prepare берёт оригинальный all_train.txt из LEGACY_SPLITS, сверяет Git blob SHA-1 и помещает переносимый список в benchmark/all_train.tsv.gz. Затем проверяет доступность и декодирование аудио во всех шести списках. Интернет для подготовки данных не требуется. Пять тестовых списков уже включены. Если all_train.txt изменён, возьми оригинальный файл из репозитория MariiiaIvanova/workPipeline, lab6/benchmark/splits/all_train.txt с Git blob 9fabf1c721d10b6734dd2f39d70af6cf895805af. После успешного импорта LEGACY_SPLITS больше не используется.

```bash
cat output/current/audit.json
head output/current/age_differences.tsv
```

Для модели положи имеющийся многоязычный tiny.pt в weights/tiny.pt. Если весов нет и сервер имеет доступ в интернет, выполни один раз `make weights`. Для сборки образа также нужен доступ к реестру Docker, пакетам Debian и Python. Затем:

```bash
python3 app/split_validation.py --source output/current --dest output/validation_seed42 --seed 42
make smoke
make train
```

Smoke использует два реальных примера разного возраста, проверяет конечность loss и градиентов, делает шаг AdamW и вызов модели в eval. Длительный запуск по умолчанию сохраняет результаты в output/runs/whisper_tiny_ccc/. Выбери новое имя папки для нового эксперимента. Для продолжения после последней законченной эпохи выполни `make resume` с теми же параметрами и подготовленными списками.

## Один конфиг с путями

| Переменная в .env | Что должно лежать в папке | Путь в контейнере |
|---|---|---|
| TIMIT_ROOT | scp/{train,test}/{wav.scp,utt2age_reg} и wav16k/{train,test} | /data/timit |
| NNCES_AUDIO_ROOT | Содержимое внутреннего Read_Speech_Data, включая 10Y и 12Y | /data/nnces |
| NNCES_SCP_ROOT | wav.scp и utt2age_reg | /data/nnces_scp |
| AGEVOX_AUDIO_ROOT | Аудио VoxCeleb2, начиная с id…/видео/запись | /data/agevoxceleb |
| VOICEBIO_ROOT | Внутренняя папка voice_biometrics_age с id… | /data/voicebio |
| SENIORTALK_ROOT | Папка полного корпуса с wav/ | /data/seniortalk |

Данные подключаются read-only. Для TIMIT ключ записи сопоставляется с wav.scp только внутри исходного split, для NNCES используется часть пути после последнего Read_Speech_Data/. Метки возраста из scp связываются по ID. При расхождении возраст из фиксированного бенчмарка сохраняется, оба значения записываются в age_differences.tsv для проверки. Для остальных корпусов метки уже сохранены в переносимых списках. Каталог AgeVoxCeleb с разметкой и таблица VoiceBio нужны при построении нового бенчмарка с нуля.

Каждая подготовка создаёт отдельный каталог output/splits-… и после успеха переключает ссылку output/current. Аудит содержит числа исходных, выбранных и оставшихся строк и хеши списков. Повторные пути, пересечение train/test по ID диктора внутри корпуса, отсутствие файла или неоднозначный TIMIT ID останавливают подготовку. При ошибке предыдущая успешная версия сохраняется.

| Список | Исходных записей |
|---|---:|
| all_train | 159287 |
| timit_test | 1680 |
| nnces_test | 1500 |
| agevoxceleb_test | 16050 |
| seniortalk_test | 50648 |
| voicebio_test | 791 |

Быстрый предварительный проход по путям: `make prepare ARGS=--paths-only`. Для полного запуска затем выполни `make prepare`. Чтобы разрешить исключение только повреждённых при декодировании записей, используй `make prepare ARGS=--exclude-decode-errors`, затем проверь excluded.tsv и audit.json. Ошибки отсутствующих файлов остаются обязательными к исправлению.

Короткий тест SeniorTalk: `make prepare ARGS="--senior-per-speaker 20 --seed 42"`. Этот выбор относится ко всему эксперименту. Используй один и тот же подготовленный каталог для всех сравниваемых экстракторов. Полный SeniorTalk используется по умолчанию.

## Обучение и результаты

Без `--vad-cache` сохраняется прежний протокол v1: сигнал приводится к моно, 16 кГц и четырём секундам. Длинные записи обрезаются случайно на train и по центру на test, короткие дополняются нулями. Применяется нормировка по пику. Log-mel (80 полос) вычисляется для каждой записи отдельно. Все четыре блока энкодера tiny дообучаются. После TDNN (1024) считаются среднее и стандартное отклонение по времени, затем maxout (512), BatchNorm и согласованная RegAgeHead2 с clamp от 0 до 100. Смещение последнего слоя инициализируется средним возрастом train.

По умолчанию AdamW, lr 0.0001, weight decay 0.0001, cosine scheduler, batch 32, seed 42, loss 1 − CCC по батчу. Неполный последний батч сохраняется. Если остаётся одна запись, она присоединяется к предыдущему батчу. Для MSE задай отдельную папку:

```bash
make train ARGS="--loss mse --run /output/runs/whisper_tiny_mse"
```

Папка эксперимента содержит best.pt с лучшими весами, selection.json с выбранной эпохой, config.json с настройками и хешами, history.json, last.pt с состоянием модели, оптимизатора, планировщика и генераторов, metrics.json и пять CSV с предсказаниями. В metrics.json записываются MAE и RMSE в годах, средняя знаковая ошибка (прогноз минус возраст) и MAE с равным весом дикторов. После прерывания во время теста make resume возобновляет оценку из последнего checkpoint.

Для нового экстрактора реализуй модуль с входом waveform [B,T], выходом [B,D,T′] и атрибутом output_dim, зарегистрируй его в app/extractors/__init__.py и передай имя через --extractor. Препроцессинг относится к конкретному экстрактору. Реализованы `whisper_tiny`, `wavlm_base`, `wav2vec2_base`, `hubert_base` и `ecapa_tdnn`.

## Передача проекта

После первой подготовки выполни:

```bash
make pack
```

Архив dist/nir-age.zip содержит код, Dockerfile, compose.yaml, env.example и все шесть переносимых списков, включая train. Аудио, рабочий .env, веса и результаты в архив не входят. Получатель распаковывает архив, заполняет .env путями своих копий тех же корпусов и выполняет команды сборки, подготовки и запуска. Для офлайн-сдачи можно также передать файл образа и веса отдельно:

```bash
docker image save -o dist/nir-age-image.tar nir-age:whisper-tiny
# На принимающей машине вместо make build:
docker image load -i dist/nir-age-image.tar
```

## Получение корпусов

На описанном сервере используй существующие копии. На новой машине размести доступные тебе копии TIMIT, NNCES, VoxCeleb2 и VoiceBiometricAge в структуре из таблицы. SeniorTalk можно подготовить отдельно в пустом каталоге. Команды ниже используют отдельное окружение загрузчика:

```bash
python3.10 -m venv ../seniortalk_venv
../seniortalk_venv/bin/python -m pip install -r requirements-download.txt
. ./.env
../seniortalk_venv/bin/python tools/download_seniortalk.py "$SENIORTALK_ROOT"
```

## Если Docker пока недоступен

На сервере с системным FFmpeg и Python 3.10 можно использовать тот же код и .env в nir_venv. Если окружение уже создано, начни с его активации.

```bash
python3.10 -m venv ../nir_venv
source ../nir_venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
make prepare-native
python app/split_validation.py --source output/native/current --dest output/native/validation_seed42 --seed 42
mkdir -p weights
# Помести tiny.pt в weights/ или скачай веса один раз:
python -c "import whisper; whisper.load_model('tiny', device='cpu', download_root='weights')"
. ./.env
export CUDA_VISIBLE_DEVICES="$GPU_ID"
python app/train.py --splits output/native/validation_seed42 --weights weights/tiny.pt --smoke
python app/train.py --splits output/native/validation_seed42 --weights weights/tiny.pt --run output/native/runs/whisper_tiny_ccc
```

Нативная подготовка записывает пути хоста в output/native. Docker использует пути контейнера в output/current. Фиксированные списки benchmark/ общие.

## Фиксированная validation (протокол v1)

Повторное декодирование аудио не требуется. `app/split_validation.py` проверяет хеши исходных списков и отсутствие пересечений дикторов train/test. В каждом корпусе дикторы сортируются по медианному возрасту и делятся на группы; из каждой группы выбирается один диктор фиксированным генератором. Созданный каталог нельзя перезаписывать: используйте его для всех моделей. `partition.json` хранит seed, метод, размеры и хеши. Исходные `all_train` и пять тестов копируются без изменений; обучение читает `train.txt`.

AdamW, lr=1e-4, weight_decay=1e-4, batch=32, 30 эпох, cosine scheduler, loss=1-CCC. Веса экстрактора дообучаются. Validation использует центральные 4 секунды, без случайной обрезки. Критерий выбора — среднее трёх MAE по записям (равный вес корпусов). При равенстве сохраняется более ранняя эпоха. Последний checkpoint включает оптимизатор, scheduler, RNG и лучшие веса для надёжного resume. Старые эксперименты без validation несовместимы с этим протоколом и остаются отдельными результатами.

Запуск нового эксперимента требует новой папки `--run`. Для продолжения используйте ту же команду с `--resume`, теми же списками и числом эпох. В консоль выводятся validation после каждой эпохи и метрики каждого из пяти тестов.

### Измерение времени

Новые запуски записывают `timing.json`: отдельная сессия на каждый запуск/resume, начало и конец в UTC, статус, общее прошедшее время и длительность обучения/validation каждой эпохи и итогового тестирования. Используется монотонный `time.perf_counter`; GPU синхронизируется на границах этапов. Время обучения включает чтение аудио; общее время также включает инициализацию и сохранение checkpoint. При resume время простоя между запусками не включается. При жёстком завершении процесса последняя запись может оставаться со статусом `running`; потерянное время не восстанавливается. Старые результаты не получают ретроспективных замеров.

### Команды без Docker

После активации Python-окружения доступны `make split-native`, `make smoke-native`, `make train-native`, `make resume-native`, `make check`. Разбиение создаётся только один раз. Для нового обучения задайте новую папку: `make train-native NATIVE_RUN=output/native/runs/new_experiment`. Параметры передаются через `ARGS`, например `ARGS="--extractor whisper_tiny"`. Выбор GPU остаётся через `CUDA_VISIBLE_DEVICES`. Эти команды используют те же defaults `app/train.py`, что и прямой запуск Python.

## WavLM Base и сохранение запуска Whisper

Используется официальный `torchaudio.pipelines.WAVLM_BASE` (LibriSpeech 960 h), не Base+ и не Large: https://docs.pytorch.org/audio/2.4.0/generated/torchaudio.pipelines.WAVLM_BASE.html. Зависимости не меняются. Адаптер строит публичную модель `torchaudio.models.wavlm_base` с настройками bundle версии 2.4.1: projection/attention/output dropout=0.1, FF intermediate dropout=0, LayerDrop=0.05. Эти настройки относятся к предобученному экстрактору.

Вход — общий waveform 16 кГц, 4 секунды после существующей обработки. Дополнительная нормировка waveform для WAVLM_BASE не требуется. Выход последнего слоя — `[B,768,T]` (199 кадров для 64000 отсчётов). Все веса дообучаются; ASR-голова не добавляется. Общая сеть, AdamW, loss, batch, списки и выбор лучшего checkpoint сохранены. Для Whisper по-прежнему используются его log-mel и 384 признака.

```bash
source ../nir_venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
python tools/download_weights.py --extractor wavlm_base
python tests/check_extractor.py --extractor wavlm_base --weights weights/wavlm_base.pth --batch-size 32
bash tools/run_experiment.sh wavlm_base weights/wavlm_base.pth output/native/runs/wavlm_base_adamw_val_seed42
```

Скачивание выполняется отдельно. Обучение загружает только локальный файл; SHA-256 весов записывается в конфиг. Не запускайте повторную команду, пока эксперимент уже идёт.

Whisper остаётся доступен без изменения своей модели:

```bash
python app/train.py --extractor whisper_tiny --weights weights/tiny.pt --splits output/native/validation_seed42 --smoke
# Для нового полного эксперимента задайте новую папку:
bash tools/run_experiment.sh whisper_tiny weights/tiny.pt output/native/runs/whisper_new
```

Makefile также поддерживает явный выбор весов: `make train-native NATIVE_WEIGHTS=weights/wavlm_base.pth NATIVE_RUN=output/native/runs/wavlm_new ARGS="--extractor wavlm_base"`. Defaults Whisper сохранены.

## Речь и полная оценка записи (протокол v2)

Новый режим включается явно аргументом `--vad-cache`. Архитектура Whisper/WavLM,
AdamW, loss `1−CCC`, 30 эпох, batch 32, lr, scheduler и фиксированная validation
сохраняются. Старые результаты относятся к v1; для v2 нужна новая папка запуска.
Сравнивать экстракторы следует на одном протоколе и одном VAD-кэше.

### Подготовка речи

Используется [официальный Brouhaha](https://github.com/marianne-m/brouhaha-vad),
ревизия `9132cbe62ac78f90abdbc21bcf6ec6cfe9bb4891`, checkpoint
`models/best/checkpoints/best.ckpt`. Пороги onset/offset — 0.780,
минимальные длительности речи/паузы — 0. Исходные файлы не перезаписываются:
в SQLite сохраняются интервалы в отсчётах моно 16 кГц.
SNR и C50 не используются для дополнительной фильтрации.

```bash
# Один раз; основное nir_venv уже должно быть установлено.
bash tools/setup_vad.sh
export CUDA_VISIBLE_DEVICES=0
export MPLCONFIGDIR=/tmp/nir-matplotlib
export HF_HOME=/tmp/nir-hf
make prepare-vad
# Эту же команду можно повторить после прерывания: обработанные записи пропускаются.
```

`.venv-vad` содержит отдельные зависимости VAD и использует torch из `nir_venv`.
Основное окружение обучения не изменяется; для чтения готового кэша Brouhaha не нужен.
При переносе проекта окружения надо создать заново. Подготовка может работать на CPU:
`make prepare-vad ARGS="--device cpu"`.

В `output/native/vad_brouhaha/` находятся:

| Файл | Назначение |
|---|---|
| `speech.sqlite` | Границы речи каждой исходной записи |
| `config.json` | Параметры VAD, версии, хеш весов и списков |
| `progress.json` | Промежуточные счётчики и время текущего прохода |
| `report.json` | Итоговые количества и длительности по каждому списку |
| `unusable.csv` | Записи без обнаруженной речи и ошибки обработки |
| `manifest.json` | Признак завершения и контрольная сумма кэша |

Ошибки чтения/детектора не допускают публикации готового manifest.
Готовый кэш неизменяем; при смене настроек нужна другая папка `--output`.
Обучение проверяет соответствие кэша спискам и его контрольную сумму;
при изменении размера/времени модификации исходного аудио останавливается.
Списки train/validation/test и принадлежность дикторов не меняются.

### Обработка аудио и окна

1. Декодирование, усреднение каналов до моно, ресемплинг до 16 кГц.
2. Сохранение только интервалов, которые Brouhaha признал речью. Интервалы одной
   записи соединяются в исходном порядке; разные записи никогда не смешиваются.
3. Train: случайные 4 секунды речи на запись в каждой эпохе. Если речи меньше,
   она повторяется циклически до 4 секунд.
4. Validation **и все пять test**: вся речь записи разбивается на окна по 4 секунды
   без перекрытия. Последнее короткое окно также зацикливается.
5. Каждое окно нормируется по пику. Batch 32 означает 32 примера на train
   и до 32 окон на validation/test; окна поступают потоком.
6. Возраст записи: `sum(t_i * prediction_i) / sum(t_i)`, где `t_i` — длительность
   исходной речи окна **до повторения**. Это эквивалентно весам `w_i=t_i/4`.
   Например, 9 секунд дают веса 4:4:1. MAE и другие метрики считаются по записям,
   а не по окнам. Лучший checkpoint выбирается по прежнему validation macro MAE.

Если речь не обнаружена, запись не подменяется тишиной: на train она исключается
с сохранением `train_no_speech.json`. В test CSV остаётся строка `status=no_speech`
без прогноза; метрики validation/test содержат `n_total`, `n_no_speech`, `coverage`.
Метрики относятся к записям с обнаруженной речью, поэтому coverage необходимо
показывать вместе с ними. Если в целом корпусе нет речи, оценка завершается ошибкой.
VAD не гарантирует идеального удаления шума; без ручной разметки точность детектора
на этих корпусах не измерена.

### Запуск после завершения VAD

```bash
source ../nir_venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
python app/train.py --extractor whisper_tiny --weights weights/tiny.pt \
  --splits output/native/validation_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite --smoke
bash tools/run_experiment.sh whisper_tiny weights/tiny.pt \
  output/native/runs/whisper_tiny_brouhaha_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite
```

Для WavLM дополнительно задаются параметры оптимизации из таблицы в начале README.
`--resume` требует исходной конфигурации, включая тот же кэш.
Проверка формулы, зацикливания, отсутствия речи и работы нескольких workers:
`python tests/test_speech_windows.py`.

## ECAPA-TDNN: установка и проверка

Адаптер `ecapa_tdnn` использует `speechbrain/spkrec-ecapa-voxceleb`, ревизию
`0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`. Загружается только
`embedding_model.ckpt`; SHA-256:
`0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2`.
Загрузчик проверяет хеш и строгое соответствие параметров модели на CPU, затем
публикует файл и `manifest.json` в `weights/ecapa_tdnn/`. Обучение работает офлайн.

Путь признаков: общие окна речи 16 кГц → 80 log-filterbank каналов (окно 25 мс,
шаг 10 мс, FFT 400) → вычитание среднего по времени → ECAPA → выход MFA до
attentive pooling `[B,3072,T]` → общая сеть возраста. Для 4 с получается 401 кадр.
Стандартные pooling, speaker embedding и классификатор дикторов не используются.
Обучаемая часть экстрактора содержит около 18 млн параметров. Обработка VAD,
зацикливание и длительности для взвешивания остаются общими.

**Ограничение сравнения:** авторские веса обучены на VoxCeleb1+VoxCeleb2. В опубликованном
списке классов найдено 497 из 498 ID дикторов нашего AgeVoxCeleb test. Это пересечение
дикторов, а не проверка совпадения файлов. Результат на этом тесте нельзя трактовать
как оценку на полностью незнакомых ECAPA дикторах.

Зависимости ECAPA устанавливаются отдельно, чтобы не обновлять `nir_venv`, используемый
Whisper/WavLM/wav2vec2. Окружение наследует доступ к его пакетам через `.pth`, но новые
пакеты устанавливаются только в `.venv-ecapa`. Поэтому окружения надо сохранять вместе;
при переносе создать заново. Torch/Torchaudio остаются 2.4.1+cu121, SpeechBrain — 0.5.16.

```bash
../nir_venv/bin/python -m venv .venv-ecapa
../nir_venv/bin/python - <<'PY'
import sysconfig
from pathlib import Path
site = next(Path('.venv-ecapa/lib').glob('python*/site-packages'))
(site / 'nir_base.pth').write_text(sysconfig.get_path('purelib') + '\n')
PY
.venv-ecapa/bin/python -m pip install -r requirements-ecapa.txt
.venv-ecapa/bin/python -m pip check
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv-ecapa/bin/python \
  tools/download_weights.py --extractor ecapa_tdnn
```

`tests/check_extractor.py` — постоянная техническая проверка для всех экстракторов,
не эксперимент: два шага на выбранном батче, проверка градиентов, выхода, повторного
инференса и памяти. Веса изменяются только в памяти процесса, файл не перезаписывается.
Её не нужно удалять после подключения ECAPA. Для GPU указывать **только свободную карту**;
перед проверкой убедиться, что выбранная карта свободна.

```bash
# Проверка на одной свободной GPU 0, batch 32 и том же VAD:
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv-ecapa/bin/python \
  tests/check_extractor.py --extractor ecapa_tdnn \
  --weights weights/ecapa_tdnn/embedding_model.ckpt \
  --vad-cache output/native/vad_brouhaha/speech.sqlite --batch-size 32
# Вариант без GPU: добавить --device cpu --batch-size 2.
```

ECAPA запущена пользователем 25.11.2026 на GPU 0 с `--workers 0`;
каталог `ecapa_tdnn_brouhaha_warmup1_seed42`, лог
`logs/ecapa_tdnn-brouhaha-30ep-warmup1-nw0.log`. Команду ниже повторно не запускать.
Batch 32 проверен 25.11.2026 на GPU 0 (GTX 1080 Ti): два шага на реальном аудио
с VAD, выход `[32,3072,401]`, пик выделенной памяти 2780 МиБ,
зарезервированной — 3090 МиБ. Проверка CPU с batch 2 также прошла.
Это проверка работоспособности, а не оценка качества или длительности обучения. Текущий
`--parallel-encoder` для ECAPA намеренно отклоняется из-за её внутренних BatchNorm.
Для двух GPU потребуется отдельно проверенная политика статистик нормализации.

```bash
CUDA_VISIBLE_DEVICES=0 NIR_PYTHON=.venv-ecapa/bin/python \
NIR_LOG_FILE=logs/ecapa_tdnn-brouhaha-30ep-warmup1-nw0.log \
bash tools/run_experiment.sh ecapa_tdnn weights/ecapa_tdnn/embedding_model.ckpt \
  output/native/runs/ecapa_tdnn_brouhaha_warmup1_seed42 \
  --vad-cache output/native/vad_brouhaha/speech.sqlite \
  --epochs 30 --batch-size 32 --lr 1e-4 --encoder-lr 1e-5 \
  --grad-clip 1 --warmup-epochs 1 --weight-decay 1e-4 --seed 42 --workers 0
```
