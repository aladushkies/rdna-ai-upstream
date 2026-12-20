# Аудит: патчи `stew675/llama-cpp-rdna-boosts` vs upstream llama.cpp

**Дата аудита:** 2026-12-19
**Объект:** patch set `stew675/llama-cpp-rdna-boosts` — 21 патч (20 официальных блоков `0000`–`0019` + временный `0300`),
релиз `v20-8e821c729-r535`, fork point upstream `8e821c729` (re-base от 2026-12-06).
**Upstream:** `ggml-org/llama.cpp` (включая ggml как часть репозитория).
**Метод:** страницы GitHub (репозиторий rdna-boosts, PR upstream), поиск по вебу.
Статус ставится только по проверяемым источникам; где установить не удалось — так и написано.

## Итоги подсчёта (из 21)

| Статус | Кол-во | Блоки |
|---|---|---|
| Полностью влит как целое | **0** | — |
| Частично влит (часть блока уже в upstream, остальное — нет) | **9** | 0003, 0004, 0005, 0006, 0008, 0009, 0010, 0012, 0013 |
| Открытый PR в upstream (целиком или часть блока) | **0** | — (PR #27210, блок 0013, ЗАКРЫТ без мержа 2026-12-06 — см. исправление ниже) |
| Не предлагался в upstream (поиск не нашёл PR) | **11** | 0000, 0001, 0002, 0007, 0014, 0015, 0016, 0017, 0018, 0019, 0300 |
| Не удалось установить | **1** | 0011 |

**Главный вывод:** ни один из 21 блоков не влит в upstream целиком. Влиты только
отдельные *возможности*, которые эти блоки расширяют (тип BF16 KV, архитектура qwen4exp,
базовый MTP, MoE-кэш, chunked GDN, few-row MMQ). Сам код rdna-boosts в upstream
практически не предлагался: единственный PR автора набора — #27210
(adaptive MTP) — закрыт без мержа 2026-12-06, открытых PR автора набора сейчас нет. Это подтверждает оценку из плана (L-1): upstreaming — это перенос
поштучно, а не «забрать набор».

## Таблица: 21 патч

| Патч | Тема | Статус | Ссылка | Примечание |
|---|---|---|---|---|
| `0000` (F0) | Фундамент: слоты op/subtype, split-axis словарь, параметры `graph_optimize`, Meta split-state, зависимости аллокатора | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Инфраструктура форка. Пересечение по теме: ggml 1.3.0 добавил sharing compute buffers между аллокаторами/планировщиками — но это независимая реализация upstream, не этот патч |
| `0001` (F1) | Сcaffolding CUDA-бэкенда: context/pool/slab/arena/VMM, KV-pool, graph capture+replay, staging transport, q8_1 cache, `common.cuh`, диспетчер | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Upstream имеет собственные pool/VMM/graph; версия форка в upstream не предлагалась |
| `0002` (F1) | Гибридный HIP all-reduce + RDNA4-gate, per-model large-tensor arm (copy engine или RCCL) | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Upstream internal AllReduce покрывает только 2 устройства; гибридный вариант в upstream не найден. README форка: all-reduce «gated to RDNA4 pending community verification on RDNA3 pairs» |
| `0003` (F2) | Quantize/dispatch API: `type_src1`/`n_chunks`, GLU-квантайзеры, сигнатуры mmq/mmvq/mmvf, `mmf32`, BF16 src1 cache, vec-dot (VDR, Q6_K), `mmvq-rdna` | Частично влит | https://github.com/ggml-org/llama.cpp/pull/32224 | Влит аналог части: few-row MMQ на int8 WMMA — PR #32224, коммит b12836, влит 28.11.2026 (Q4_K/Q5_K/Q6_K/IQ4_NL, 3–16 колонок; позже расширен на RDNA4). Остальное (BF16 src1 cache, VDR-семейство, 2–8-колоночный verify от burnoutIA) в upstream не найдено |
| `0004` (F3) | Flash-attention: tile/MMA/band, нативные квантованные K/V-пары, derived kq mask, padded GQA-6 fold, BF16 destination arm | Частично влит | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` + `fattn-vec-instance-*-bf16.cu` | WMMA FA в upstream ЕСТЬ как `fattn-mma-f16.cuh` (f16-only, 21 инстанс, bf16 MMA-инстансов нет). BF16 K/V — через vec FA (`fattn-vec-instance-*-bf16.cu`), не через MMA. **Исправление цитаты (Василий, 2026-12-19): PR #30885 — это фикс типа операнда bf16 WMMA («hip: fix bf16 WMMA operand vector type for gfx11/gfx12»), а НЕ доказательство WMMA FA + BF16 KV; как доказательство он не годится.** Band, GQA-6 fold, derived kq mask, BF16 destination arm — только в форке. Связанный открытый PR: #33992 (kv_rows MMA FA, см. §2). Контекст: в июле 2026 upstream удалил rocWMMA FA-ядро; в issue #26220 мейнтейнер 05.09.2026 ответил, что WMMA-ядро возвращать не будут |
| `0005` (F3) | Gated-delta-net: chunked prefill (bf16/gfx11), conv, conv-store, gather deferral, ssm/epi/prescan | Частично влит | https://github.com/ggml-org/llama.cpp/releases (ggml v0.27.0) | Chunked GDN-ядра для CUDA/HIP есть в upstream с ggml v0.27.0 (15.10.2026). Вариант форка — bf16/gfx11 WMMA-порты ядер libr4d (Apache-2.0, `third_party/radiance/`) — в upstream не предлагался |
| `0006` (F3) | MoE: MMB-квантованный prefill GEMM (dense+routed), top-k routing, weighted reduction и её fold, routed decode | Частично влит | https://github.com/ggml-org/llama.cpp | Upstream имеет MUL_MAT_ID / routed GEMM и top-k. MMB (bf16-WMMA dequant-weight GEMM, из форка pwilkin strix-halo) и exact INT8-WMMA k-quant routed-expert path (r565) — только в форке |
| `0007` (F3) | Малые ядра: norm, norm-gated, unary, ple-conv, set-rows, getrows, rope, convert, argsort, top-k, ssm-scan, concat, pool | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Сами ops есть в upstream; RDNA-тюнингованные варианты форка в upstream не предлагались |
| `0008` (F3) | Expert-cache engine: slab residency, hooks, UMA store (CUDA-сторона) | Частично влит | https://github.com/ggml-org/llama.cpp/pull/33698 | Upstream реализовал **свой** MoE-кэш: влит 07.10.2026, расширен в v1.2.0 (16.12.2026): in-graph lookup #33963, reuse prefill scratch #33473, pipelined direct I/O #33698, pinning #33612, `--moe-cache-fit` #34318 (b13435). Slab/UMA-движок форка (`MOE_EXPERT_CACHE_MIB`, `--moe-cache-cpu-share` принят и игнорируется) в upstream не предлагался |
| `0009` (F3) | TQ1_0/TQ2_0 (тернарные) веса на GPU — MUL_MAT, GET_ROWS, де-квант; bit-identical CPU AVX2-пути | Частично влит | `ggml/src/ggml-cuda/mmq-instance-tq1_0.cu`, `mmq-instance-tq2_0.cu`, `getrows.cu`, `dequantize.cuh` | **Разрешено проверкой по коду upstream (2026-12-19): GPU-ядра для TQ1_0/TQ2_0 в upstream ЕСТЬ** — MUL_MAT (`mmq-instance-tq1_0.cu`, `mmq-instance-tq2_0.cu`, кейсы в `mmq.cu`), GET_ROWS (`getrows.cu`: `dequantize_tq1_0`/`dequantize_tq2_0`), де-квант (`dequantize.cuh`). Что именно из тюнинга форка сверх этого — требует диффа. Отличие: ggml v1.3.0 добавил **другой** тернарный формат PTQ1_0 (group size 128). |
| `0010` (F3) | qwen4exp: hyper-connection kernels, lightning indexer, QSA pack | Частично влит | https://github.com/ggml-org/llama.cpp/pull/33626 | **Архитектура в upstream есть:** qwen4exp добавлен PR #27742 (авг 2026, build 10660); qwen4_moe — PR #33626, влит 03.12.2026 (коммит `74e7f446`, nightly b12969, v1.1.1). HC-kernels, lightning indexer, QSA pack — только в форке |
| `0011` (F4) | Fusion extension: ordering TU, matchers диспетчера, upstream anchors, reader-count rules | Не удалось установить | https://github.com/stew675/llama-cpp-rdna-boosts | **Остаётся unknown (проверка по коду upstream 2026-12-19):** отдельные фьюжны в upstream ЕСТЬ — kv_rows в FA (`fattn-common.cuh`, `fattn-mma-f16.cuh`, #33007) и BF16 residual fuse в MMVQ/MMVF (`mmvq.cu`, `mmvf.cu`, #33381). Но сам фреймворк extension (ordering TU, matchers, upstream anchors, reader-count rules) в upstream не найден — это не то же самое, что отдельные фьюжны. Для закрытия нужен дифф кода extension форка против upstream. |
| `0012` (F5) | Seams модели/лоадера/графа/контекста: тип BF16 KV, cparams, graph builder, loader hook, `llama-ext`, state pipeline, mask forwards | Частично влит | https://github.com/ggml-org/llama.cpp | Тип BF16 KV есть в upstream: `-ctk/-ctv` принимают `bf16`, FA-инстанциации для bf16 компилируются по умолчанию. Остальное (loader hook, state pipeline, mask forwards) — только в форке |
| `0013` (F5/F6) | MTP draft: adaptive draft depth, draft vocab subset (`--spec-draft-mtp-vocab`), draft reserve, выравнивание кэша драфтера, MTP target h-rows path | Частично влит + закрытый PR | https://github.com/ggml-org/llama.cpp/pull/27210 | Базовый MTP влит (PR #22673). **Adaptive draft depth — PR #27210 автора набора (stew675) ЗАКРЫТ без мержа 2026-12-06 (проверено по GitHub API 2026-12-19; ранее в аудите ошибочно стоял статус Open).** Если adaptive MTP всё ещё нужен — требуется новый PR, а не rebase #27210. Draft vocab subset, draft reserve, h-rows path — в upstream не найдены |
| `0014` (F6) | Streamed KV: growable region, fixed-VRAM window (`--kv-window`), attendance pool (`--kv-attendance-pool`), MTP draft ring (`--spec-draft-kv-window`); всё opt-in, default OFF | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Поиск по флагам `--kv-window` / `--spec-draft-kv-window` не дал upstream-результатов. Похожий draft-KV-window есть только в чужом форке (AlexSkellington/llama.cpp-pascal PR #47, открыт, не upstream) |
| `0015` (F6) | UMA GTT expert store и `-lme` host-expert budget (APU store / pinned per-expert pool дискретной карты) | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | APU-специфика форка; в upstream не найдено |
| `0016` (F6) | Сервер: prompt admission (max-min fair share, `-ib`, skew, duty cycle), KV admission и full stop, idle-slot parking; tool-text protection | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Upstream-сервер имеет service mode (#31489, v1.2.0), но не max-min fair-share admission и не tool-text protection (этот механизм — форк-PR #360 в репозитории rdna-boosts, не upstream) |
| `0017` (F6/F7) | CLI/args surface (по одной `add_opt()`-строке на опцию, таблица тегов `-of`), каталоги ENVIRONMENT.md / DIAGNOSTIC.md, три generated docs | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Служебный блок форка: описывает опции, которых нет в upstream |
| `0018` (F7) | Load-time model scan (GGUF tail/padding/metadata + chat template), opt-in; CPU multimodal-projector file mapping (`MTMD_MMAP`) | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | В upstream не найдено |
| `0019` (F5/F6) | Two-lane prefill: второй backend scheduler, interleaved prefill ubatches, sub-ubatch split, `--two-lane-prefill` / `-tlp` (default off) | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Поиск по названию не дал upstream-результатов; бывший optional-блок `0100`, повышен до официального в r535 |
| `0300` (F0/F1) | **TEMPORARY:** `-sm relaxed-tensor` — tensor split, допускающий реплицированный тензор с разными значениями на устройствах (`flint`/`mellum`/`mistral4`) | Не предлагался | https://github.com/stew675/llama-cpp-rdna-boosts | Временный блок по определению автора; удаление патча возвращает дерево к `-sm tensor`. В upstream не предлагался |

## Отдельная проверка: PR #33992 и b12836

### PR #33992 — `kv_rows` MMA Flash Attention на RDNA3/4 (pepijndevos)

- **Статус: ОТКРЫТ, не влит (на 2026-12-19).**
- Ссылка: https://github.com/ggml-org/llama.cpp/pull/33992
- Открыт 07.12.2026. Включает `kv_rows` MMA FA на RDNA3/4 (`AMD_WMMA_AVAILABLE`, head ≤ 256)
  с compile-time параметром `use_kv_rows`, чтобы не ронять dense prefill на RDNA3
  (безусловный `KV_indirection` роняет его на 25–29% из-за VGPR-давления).
- Положительные тесты: brianwitte (R9700, gfx1201, ROCm 10.2.0, 10.12.2026), m-check1B
  (R9700, Qwen4-35B-A3B, 12.12.2026: prefill на 147K контексте +54.7%, decode +75.8%),
  holden093 (RX 7900 XTX, 393K контекст, 18.12.2026).
- Проблема: комментарий от 18.12.2026 — PR больше не применяется чисто на master
  (конфликты в `fattn-mma-f16.cuh`); записи о мерже на странице PR нет.
- Связанные свежие PR/коммиты:
  - #33803 (Script-Kitty01) — тот же `use_kv_rows` для Volta; открыт 07.12.2026
    (по описанию #33992, whoever merges second — rebase; точный статус #33803
    на 2026-12-19 не установлен — страница не показала бейдж состояния).
  - #33007 — Qwen4 QSA selection через K/V row lists (используется обоими PR выше);
    статус на 2026-12-19 не установлен.
  - #33172 — `vulkan: add support for kv rows to Flash Attention`, влит (в b12946, 03.12.2026).
  - Коммит от 01.12.2026 — vec-ядро FA читает квантованные K/V через kv_rows
    (влит; другой путь, не MMA).

### b12836 — `mul_mat_q_few_wmma`

- **Статус: ВЛИТ (коммит b12836, 28.11.2026).**
- Это PR #32224: «HIP: few-row MMQ with WMMA for RDNA3.5» — port few-row MMQ на
  int8 WMMA 16×16×16 для Q4_K/Q5_K/Q6_K/IQ4_NL, до 16 src1-колонок, настроено на gfx1151;
  позже расширен на RDNA4.
- Источники: https://ainewscove.com/news/12851/,
  https://www.mindpattern.ai/s/2026-11-29-llama-cpp-s-wmma-few-row-matmul-for-rdna3-5-speeds-up-the-8-token-speculative-verify
- Связанные свежие PR:
  - #31533 — CUDA few-row MMQ (int8 tensor-core, 2–24 колонки), влит 12.11.2026.
  - #33584 — CUDA few-row MMQ для F8_E4M3, влит 05.12.2026.
  - #34229 — порог MMF для RDNA3 (`src1_ncols > 14` вместо `> 8`), влит ~15.12.2026
    (46–70% на формах n=9–14, RX 7900 XTX).

### Прочие влитые RDNA-релевантные PR (фон)

- #30885 — фикс типа операнда bf16 WMMA для gfx11/gfx12 (waltercool), **влит**
  (timeline: Merged, ноябрь 2026). Без него HIP-сборка падала с LLVM 23.
  Follow-up для CDNA (gfx908/90a/942/950) — отдельные коммиты AngryLoki, ноябрь 2026.
- #33626 — qwen4_moe, **влит 03.12.2026** (см. блок 0010).
- #33698, #33963, #33473, #33612, #34318 — MoE-кэш, **влиты** (см. блок 0008).

## Главные кандидаты на upstreaming (вывод для фазы L-1)

1. **PR #33992 (kv_rows MMA FA)** — не часть 21 блока, но прямо продолжает тему
   блока 0004; открыт, с сильными тестами на RDNA3/4, но mergeable=false
   (конфликт мержа на 18.12.2026) — требует rebase. Родственный #33803 (Volta)
   мержится первым или вторым — следить за порядком.
2. **Блок 0013 (adaptive MTP) — ПЕРЕСМОТР:** PR #27210 ЗАКРЫТ без мержа
   2026-12-06 (проверено по GitHub API 2026-12-19; Василий нашёл расхождение
   с аудитом, где стоял статус Open). Как открытый кандидат #27210 выбывает.
   Если adaptive MTP всё ещё нужен — открывать новый PR с нуля, а не rebase.
   Ограничение: upstream ограничивает 2 открытыми PR на человека.
3. **Блок 0009 — TQ1_0/TQ2_0 GPU-ядра** — единственная в наборе возможность,
   которой в upstream нет аналога (если проверка по коду подтвердит отсутствие
   GPU-поддержки TQ). Небольшой, самодостаточный, с эталоном точности (CPU AVX2).
4. **Блок 0002 — гибридный all-reduce** — маленький, self-contained, но gated
   к RDNA4 «pending community verification on RDNA3 pairs» — сначала нужна
   верификация на паре RDNA3.
5. **Блок 0014 — streamed KV** — уникальная возможность, но большая и архитектурная;
   upstream, скорее всего, потребует дробления. Не первый кандидат.
6. **Блоки 0004/0005/0006 (FA band, chunked GDN bf16, MMB)** — самые ценные
   по производительности, но самые трудные для upstream: мейнтейнер уже отказал
   в возврате WMMA FA-ядра (issue #26220), а chunked GDN и MoE-GEMM в upstream
   уже есть в других реализациях — придётся доказывать преимущество над ними,
   а не отсутствие аналога.

## Что не удалось проверить

- **Блок 0009:** есть ли в upstream CUDA/HIP-ядра для TQ1_0/TQ2_0 (MUL_MAT/GET_ROWS).
  Требуется чтение кода upstream (`ggml-cuda`), а не поиск по вебу.
- **Блок 0011:** точное пересечение fusion extension с upstream-фьюжнами
  (#33007, #33381). Требуется чтение кода.
- **PR #33803 и #33007:** точный статус на 2026-12-19 (открыт/влит) — страницы
  не показали бейдж состояния; известно только, что оба были открыты 07.12.2026.
- **Блок 0000/0001:** не проверялось построчно, какие именно hunks пересекаются
  с upstream-реализациями (compute-buffer sharing в ggml 1.3.0, VMM/pool/graph).
  Требуется дифф по коду.
- **Папка `upstream/` в репозитории rdna-boosts** (кандидаты в PR по версии автора):
  содержимое не открывалось — в README и сторонних обзорах нет перечня,
  какие блоки автор считает кандидатами.

## Источники

- https://github.com/stew675/llama-cpp-rdna-boosts (README, таблица блоков 0000–0019 + 0300;
  релиз v20-8e821c729-r535; раздел «Upstreaming to mainline llama.cpp»)
- https://github.com/ggml-org/llama.cpp/pull/33992
- https://github.com/ggml-org/llama.cpp/pull/27210 (статус Closed, не влит, закрыт 2026-12-06; проверено по GitHub API 2026-12-19 — исправление аудита, ранее ошибочно стоял Open)
- https://github.com/ggml-org/llama.cpp/pull/30885 (Merged)
- https://github.com/ggml-org/llama.cpp/pull/33803
- https://github.com/ggml-org/llama.cpp/pull/32224 (= b12836, влит 28.11.2026)
- https://github.com/ggml-org/llama.cpp/pull/33626 (влит 03.12.2026)
- https://github.com/ggml-org/llama.cpp/pull/33698 (MoE cache direct I/O)
- ggml v0.27.0 release notes (chunked GDN для CUDA/HIP)
- llama.cpp v1.2.0 (16.12.2026): MoE cache, ggml 1.3.0 (PTQ1_0, BF16 compute, shared compute buffers)
- https://github.com/stew675/llama-cpp-rdna-boosts — `patches/README.md` (детали блоков)
- План: `~/workspace/telegram-agent/downloads/msg7056_.md`, §1.3
