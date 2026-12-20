# Первая строка PyTorch под RDNA: CK SDPA для gfx12 по умолчанию

Дата: 2026-12-20 ~04:45 MSK. Автор: Виталя (subagent). Статус: патч написан
и проверен всем, что проверяется без GPU. На живой карте НЕ проверен.
Astra review 2026-12-20: APPROVED WITH NOTES — причинная связь с #10054
понижена до гипотезы (см. пункт 2 и NOT VERIFIED 1/4); сам патч признан
узким и корректным.

## Какой пробел закрывает (источник — аудит, не выдумка)

**R-10 из `audit.md` (локальный файл, строки 134–150): «SDPA FLASH/EFFICIENT
падают с `hipErrorInvalidImage` на `gfx1201` (ROCm 10.2 nightly)»** —
`torch.nn.functional.scaled_dot_product_attention` с бэкендами FLASH и
EFFICIENT падает, MATH-бэкенд и обычный matmul работают. SDPA — дефолтный
attention в Transformers/diffusers, поэтому падение бьёт и по LLM, и по
diffusion. Гейт P-1 №2 (op parity, 0 silent CPU fallback) и №3 (SDPA
flash/mem-eff реально выбираются на RDNA) — красные, пока это не закрыто.

Первоисточник пробела — **ROCm/TheRock#10054 (OPEN, проверено 2026-12-20
через GitHub API)**: «SDPA FLASH and EFFICIENT fail with
hipErrorInvalidImage on the ROCm 10.2 nightly of 22 October 2026»,
torch 2.14.0+rocm10.2.0a20261022, 2× RX 9070 XT (gfx1201). Ожидаемое
поведение по issue: «flash and memory-efficient SDPA should launch a
kernel image that belongs to this card, or PyTorch should mark those
backends unavailable and fall back to MATH».

**Что НЕ использовано как пробел:** пункт 14 §5 аудита (CK SDPA в PyTorch
недоступен на gfx1201, pytorch#188113). Проверено 2026-12-20: issue
#188113 CLOSED; коммит `a59840ea89b4` (с заголовком #188114) есть в main,
датирован 2026-09-02, и в текущем main `launch_kernel_pt.hpp` уже
содержит `gfx1200`/`gfx1201`. Точность: GitHub API для самого PR #188114
отвечает `merged: false` при `state: closed` — метаданные мержа
противоречивы, поэтому «влит» как факт не утверждается; утверждается
только, что код в main есть. Брать его как «первую строку» было бы
переписыванием уже существующего кода.

## Что написано

### `pytorch-ck-sdpa-gfx12-default.patch` (18 + / 7 −, 2 файла)

Против pytorch main @ `859bf365afe2fe610a43baa39b41098fe7478d26`
(2026-12-20 00:37 UTC). Суть — одна строка смысла:

- `CMakeLists.txt` (top-level): `USE_ROCM_CK_SDPA_GFX12` — дефолт `OFF` → `ON`.
- `aten/src/ATen/CMakeLists.txt`: только комментарий приведён в
  соответствие (логика фильтра не тронута).

Почему именно это — корень, а не костыль:

1. `#188114` сделал всю source-сторону (whitelist в
   `launch_kernel_pt.hpp`, маппинг `gfx12 → gfx12` в codegen
   `aten/src/ATen/native/transformers/hip/flash_attn/ck/CMakeLists.txt`,
   runtime-список `AT_ROCM_CK_SDPA_ARCHS`), но дефолт сборки оставил OFF.
2. При дефолте OFF список `AT_ROCM_CK_SDPA_ARCHS` для колеса с
   `PYTORCH_ROCM_ARCH={..., gfx1201}` равен только `{gfx942, gfx950}` —
   CK SDPA-ядра для gfx1201 просто не компилируются в колесо. Это
   реальный пробел: путь CK для gfx12 в дефолтной сборке закрыт.
   ГИПОТЕЗА (не доказанный корень #10054): если бы падающий путь был CK,
   отсутствие ядер объясняло бы `hipErrorInvalidImage`. Но дефолтный
   ROCm FA-бэкенд — AoTriton (`Context::getROCmFAPreferredBackend()`,
   main: CK рассматривается только при явном предпочтении), а repro
   #10054 предпочтения не задаёт — значит, падающий путь по умолчанию
   AoTriton, а не CK. Поэтому вероятнее, что #10054 — это отсутствующие
   AoTriton-образы gfx1201 в wheel (или другой дефект пути AoTriton),
   и один этот патч его может не чинить. Решает только стенд: сначала
   выяснить, какой бэкенд реально падает (см. NOT VERIFIED 1).
3. Безопасность дефолта ON: тот же `aten/src/ATen/CMakeLists.txt`
   пересекает кандидатов с `PYTORCH_ROCM_ARCH` — сборка, не целящая
   gfx12, не генерирует gfx12-ядра и ничего не платит. Проверено
   тестом ниже (таблица решений).
4. `gfx11` (RDNA3, вкл. стенд gfx1101) сознательно НЕ тронут: тот же
   механизм, отдельное решение, отдельный замер — не раздувать первую
   строку.

### `repro_sdpa_gfx1201.py`

Скрипт использует входные данные и три принудительных бэкенда SDPA
из #10054. Требуется ROCm PyTorch и устройство `cuda:0` с нативной
архитектурой `gfx1201`. При заданном `HSA_OVERRIDE_GFX_VERSION`
или его варианте для отдельной карты скрипт завершает работу с
ошибкой. Для успеха нужны matmul и все три вызова SDPA
(`MATH`, `FLASH_ATTENTION`, `EFFICIENT_ATTENTION`) на этой карте.
Код выхода 1 означает ошибку среды или одного из бэкендов.

### `test_ck_sdpa_gfx12_default.py` (CPU)

Тест проверяет Git-хеши фикстур и применяет патч в отдельной временной
копии. CMake запускает исходные блоки опций и фильтр
`AT_ROCM_CK_SDPA_ARCHS`, извлечённые из файлов до и после патча.
Тест проверяет дефолты, явный выбор `gfx1201`, opt-in для gfx11,
opt-out для gfx12, список целей Instinct и отключение родительской
опции.

### `pytorch-CMakeLists.txt`, `pytorch-ATen-CMakeLists.txt`

Две CMake-фикстуры из PyTorch
`859bf365afe2fe610a43baa39b41098fe7478d26`, к которым применяется патч.

## Как проверить

Для CPU-теста нужны Git и CMake 3.27 или новее. Из корня репозитория
выполните команду

```sh
python3 patches/pytorch-first-line/test_ck_sdpa_gfx12_default.py
```

Дополнительно проверено чтением исходников main (все ссылки — файлы
pytorch main на 2026-12-20):
- `aten/src/ATen/native/transformers/hip/flash_attn/ck/CMakeLists.txt` —
  маппинг `gfx12 → gfx12` для codegen есть (значит, дефолт ON сразу
  даёт генерацию ядер, а не падает в `FATAL_ERROR`);
- `aten/src/ATen/native/transformers/hip/flash_attn/ck/launch_kernel_pt.hpp`
  — whitelist уже включает `gfx1200`/`gfx1201` (фикс #188114 на месте);
- `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:494-527` —
  ветка CK в `check_flash_attention_hardware_support` возвращает `true`
  с `TODO: Flesh out sanity checks`; `Context::getROCmFAPreferredBackend()`
  (проверено в main 2026-12-20) по умолчанию возвращает AoTriton, а CK —
  только при явном предпочтении (`TORCH_ROCM_FA_PREFER_CK` / setter) и
  при собранном CK + поддерживаемой архитектуре. То есть путь выбора
  бэкенда исправен, но дефолтный путь — AoTriton, и именно его образы
  в первую очередь подозреваются в #10054;
- поиск по открытым issue/PR pytorch: нет открытого PR, который уже
  переводит GFX12 в ON (ближайший открытый — #210091 про gfx1250,
  не про дефолт gfx12).

## Что НЕ проверено (NOT VERIFIED, только стенд)

1. **Какой бэкенд реально падает в #10054, и собран ли pinned TheRock
   nightly wheel с дефолтами CMake.** Сначала на стенде выяснить, какой
   FA-бэкенд выбирается в repro (по умолчанию — AoTriton; проверить
   также с `TORCH_ROCM_FA_PREFER_CK=1`): если падает AoTriton, этот патч
   сам по себе #10054 не чинит — нужна вторая строка про AoTriton-образы
   gfx1201. Если TheRock явно ставит `USE_ROCM_CK_SDPA_GFX12=OFF` или
   теряет объекты при упаковке колеса, патч один этот wheel тоже не
   чинит — он чинит дефолтную сборку. Решающий эксперимент на стенде с
   9070 XT: `python3 repro_sdpa_gfx1201.py` на pinned wheel (ожидается
   FAIL по #10054) с замером выбранного бэкенда, затем пересборка PyTorch
   с этим патчем (или просто `-DUSE_ROCM_CK_SDPA_GFX12=ON`) и повторный
   прогон — OK ожидается только если падающий путь был CK.
2. **Прогон патча через полную сборку PyTorch.** Здесь нет ROCm
   toolchain и GPU; `cmake --build` всего PyTorch не выполнялся.
   CPU-тест проверяет применимость патча и запускает опции и фильтр
   архитектур в CMake.
3. **Числа производительности.** Патч не ускоряет ничего сам по себе —
   он делает существующий быстрый путь (CK SDPA) существующим в
   сборке. Замеры «до/после» (MATH vs FLASH на gfx1201) — на стенде,
   после пункта 1.
4. **AoTriton-сторона #10054 — теперь ведущая гипотеза (Astra review
   2026-12-20, P1).** Дефолтный бэкенд SDPA на ROCm — AoTriton, и в #10054
   падают оба бэкенда без явного предпочтения CK. Если в pinned wheel
   отсутствуют AoTriton-образы gfx1201, их отсутствие — вопрос к упаковке
   TheRock/AoTriton, а не к этому патчу, и патч сам по себе #10054 не
   закроет. Патч закрывает CK-сторону («kernel image that belongs to
   this card» через CK, когда CK выбран); нужна ли вторая строка про
   AoTriton — решит стендовый прогон с замером бэкенда (пункт 1).

## Следующие шаги (не в этой строке)

- Стенд: пункт 1 из NOT VERIFIED (repro до/после + замер бэкенда).
- Вторая строка (по итогам стенда): если падает AoTriton — разобраться
  с AoTriton-образами gfx1201 в wheel (упаковка TheRock/AoTriton).
- Отдельным патчем: тот же дефолт ON для `USE_ROCM_CK_SDPA_GFX11`
  (стенд gfx1101) — после замера стоимости сборки.
- Отдельным патчем: дописать `TODO: Flesh out sanity checks` в
  `sdp_utils.cpp` — явная проверка `ckSDPASupported()` в ветках CK
  `check_flash_attention_hardware_support` /
  `check_mem_efficient_hardware_support`, чтобы при отсутствующих
  ядрах SDPA честно отказывалась и падала в MATH вместо
  `hipErrorInvalidImage` (вторая половина «Expected» из #10054).
