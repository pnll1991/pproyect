# Qwen4-35B-A3B: setup de Sharker en Strata vs. `pproyect` (1× RTX 3090)

Análisis del post de Sharker ([x.com/Sharker/status/2130712317155242135](https://x.com/Sharker/status/2130712317155242135),
9-dic-2026) contrastado con este repo y esta máquina. Qué ya teníamos, qué no aplica,
qué se portó a `serve/qwen4_fast_server.py` y qué queda como camino alternativo.

## 1. Lo que publicó Sharker

Tras probar 18 configuraciones (NEON/CARBON, toques iniciales con Opus 5.5), su setup final:

- **Hardware:** 2× RTX 3090 (48 GB VRAM combinadas) + 64 GB RAM.
- **Modelo/motor:** Qwen4-35B-A3B `Unsloth UD-Q8_K_XL` bajo **Strata v0.2.29** compilado `sm_86`,
  contexto 1M real con KV int8 íntegro en VRAM.
- **Velocidad:** arranque 162 tok/s → 184 (Strata + MTP oficial) → tuning final:
  perfil producción para agentes **227,1 tok/s** (código 277, prefill 9.177 tok/s, +60%);
  perfil máxima velocidad **267,5 tok/s** (`--kv-resident 262144` + `STRATA_KV_PREFETCH=1`,
  100% de los 10.240 expertos en VRAM, 213 tok/s a 287K tokens).
  En tráfico real 150K–180K: ~175–290 tok/s, >98% de acierto en caché de expertos.
  Clave: aparcar/restaurar la sesión padre de 150K–300K tokens tarda **0,2–0,3 s**
  en vez de re-leer 300K tokens en 30–35 s (caché de conversaciones).
- **Tuning especulativo:** DFlash2 `q4_0-selq4` (223 MB) + `draft_vocab_latin.bin`
  (`--spec 6 --draft-conf 0.35`) + perfil calibrado `qwen4_strp_ranks.bin` + `--prefill 8192`.
- **Fuga CJK en español = 0/48:** la model card mete `presence_penalty=1.5` en pedidos sin
  thinking y eso dispara caracteres chinos/coreanos (18,8% → 14,6% forzando 0.0, no alcanza).
  Solución: wrapper de `logit_bias` por defecto que bloquea 66.541 tokens CJK/Hangul
  (respeta tildes, ñ, ¿¡, €, emojis; desactivable por pedido con `"logit_bias": {}`), ~2% de costo.
- **Agentes largos:** `reasoning_effort: high` + `reasoning_budget_tokens: 8192` +
  `reasoning_loop_recovery: recover` (cierre limpio del `<think>`, sin monólogos de 30K–60K);
  `--conversation-cache-min-tokens 4096` (las sondas <4K no expulsan sesiones largas de los 4 slots);
  servicio systemd `MemoryMax=54G, MemorySwapMax=0, STRATA_NO_ARENA_THP=1`, visión en CPU,
  GPUs 41–56 °C, 0 Xid / 0 OOM.

## 2. Esta máquina / este repo (contraste)

| | Sharker | `pproyect` en esta máquina |
|---|---|---|
| GPU | 2× RTX 3090 (48 GB) | **1× RTX 3090 (24 GB)**, `sm_86` |
| RAM | 64 GB | **31 GiB** + swap zram 16 GiB (ver `AGENTS.md` del repo) |
| Motor Qwen4 | Strata v0.2.29, GGUF directo | `third_party/qwen4_fast/qwen4_fast_iq`, pack `.q4iq` propio |
| Pesos | UD-Q8_K_XL (~35 GB, no entra en 1 GPU con KV 1M) | GSQ-RCO **IQ3_XXS** 15 GiB (`.q4iq`) + tabla PLE IQ4_NL de 10,73 GiB en RAM UVA |
| Servicio actual | — | `qwen4-fast.service`: `--max-seq 524544 --kv int8`, 21,99/23,57 GiB VRAM, pico RAM 17,9 GiB |
| Decode 1 GPU | n/d (su cifra es con 2) | IQ3: 119 tok/s a 1M/int4, 135 a 512K/int8, 168 a 256K/int8; corto 205–654 tok/s según carga (README de `qwen4_fast`) |
| Prefill | 9.177 tok/s (2 GPU) | ~5.337 tok/s `pp8192`, ~4.305 a 256K (1 GPU) |

Por GPU, su setup **no** es más rápido que `qwen4_fast_iq`; el doble de VRAM le permite
Q8_K_XL lossless + KV int8 a 1M simultáneos, algo físicamente imposible en 24 GB
(solo KV int8 a 1M ≈ 10 GiB; ver la matemática KV en `AGENTS.md`).

Ya equivalente en `qwen4_fast_iq`: DFlash2 Q4 (159 MiB VRAM), `--df-vocab` (el análogo de
su `draft_vocab_latin`, aunque hoy el wrapper no lo pasa y rige el vocab completo),
`--expert-profile` con perfil de 19,1M de rutas (irrelevante hoy: 100% de expertos residentes,
el journal muestra `profile=round-robin` sin costo a 100% en VRAM), paridad 0-diff.
El `loop_guard` de duplicados en `serve/qwen4_fast_server.py` ya existía.

El bug del `presence_penalty=1.5` también está confirmado en el fork público de Strata
(`alesha-pro/Strata`, `terminal/serve/qwen4_dialect.py:24`, `SAMPLING_NON_THINKING`): es el default
de Strata para Qwen4 sin thinking. **En `pproyect` ese bug no aplica tal cual**:
`qwen4_fast_iq` es greedy puro (`argmax` en el `lm_head`), el wrapper ignora
`presence_penalty`/temperature/top_p y el **penalty efectivo ya es 0.0**.

## 3. Brechas detectadas antes de los cambios del 9 de diciembre

1. **Sin caché de conversaciones (la brecha grande).** `qwen4_fast_iq --mode serve` es
   *stateless*: cada `REQ <max_new> <ids…>` re-prefilla el historial completo.
   A 150K–300K tokens por turno de agente eso es re-leer ~35–70 s a 4,3k tok/s de prefill,
   exactamente el dolor que Sharker eliminó con el *parking* de Strata
   (`conversation_cache.hpp`, `--conversation-cache-min-tokens` en ese fork de Strata).
   El `serve/` de Maya sí tiene keep de conversaciones para GLM/DS/MiniMax, pero no para este path.
2. **Sin budget de `<think>`.** El razonamiento puede consumir todo `max_tokens` y dejar el
   `<think>` abierto (hoy cae en `finish_reason=length` con contenido vacío).
3. **Sin `logit_bias`/sampling en el motor.** Greedy `argmax` + drafter top-16: no hay dónde
   aplicar un ban de tokens CJK en el sampler sin tocar kernels (ver §5).

No se porta: UD-Q8_K_XL en 1 GPU, `MemoryMax=54G` (presupone 64 GB; acá el techo útil está
dictado por los 31 GiB + zram y la regla OOM de `AGENTS.md`), `STRATA_NO_ARENA_THP`
(no hay arena THP en `qwen4_fast_iq`; la tabla PLE va por mmap UVA), y
`--kv-resident`/`STRATA_KV_PREFETCH` como flags sueltos (son del motor Strata/Maya,
no existen en `qwen4_fast_iq`).

## 4. Cambios del 9 de diciembre y revisión posterior

El primer adaptador funcionaba con el binario original. La [auditoría del 11 de diciembre](AUDITORIA.md)
agregó controles al motor nativo, separó [el transporte](../serve/qwen4_runtime.py) de
[la política de chat](../serve/qwen4_fast_server.py) y unificó los reintentos.

- **Budget de razonamiento** (`_resolve_reasoning_budget` + `_generate_with_budget`):
  acepta `reasoning_budget_tokens` y los alias de Pi/llama.cpp/vLLM
  (`thinking_token_budget`, `thinking_budget`, `thinking_budget_tokens`), 0 = sin budget,
  inválido = 400. Default de servidor **8192** (configurable con
  `--reasoning-budget-tokens` del wrapper; el unit `qwen4-fast.service` no lo pasa,
  así que rige el default 8192).
  Solo actúa si `budget < max_tokens`. Al llenar el budget con el `<think>` abierto,
  inyecta el id `</think>` dentro del límite de salida. Si queda lugar, la continuación
  procesa de nuevo el prompt y la parte generada. También hay una segunda pasada cuando
  el razonamiento cerró solo pero se alcanzó ese presupuesto sin EOS. Los dos límites
  predeterminados son 8192. Para reservar espacio de respuesta, el presupuesto de
  razonamiento debe ser menor que el límite total.
- **Guarda CJK** (`_cjk_leak` + retry en el handler): si la respuesta trae caracteres
  Han/Hiragana/Katakana/Hangul y la conversación no trae ninguno, reintenta **una vez**
  con nota de steering ("responder en el idioma del usuario, sin CJK"). Opt-out:
  pedido con `logit_bias` propio o `"allow_cjk": true`. Comparte un único reintento con la
  detección de bucles. Si persiste, se puede devolver texto CJK. Los registros históricos
  muestran 0 caracteres CJK en los benchmarks locales en inglés y
  **0/4 respuestas** en prompts españoles sin thinking contra el motor real (9-dic-2026,
  servicio `qwen4-fast` arriba, verificado por HTTP; muestra chica, no tráfico de agentes).
- **`presence_penalty` explícito**: si un cliente lo manda, el wrapper loguea que se ignora
  (efectivo 0.0) en vez de fingir aplicarlo.

Las pruebas actuales se ejecutan con `python -m unittest serve.test_qwen4_fast_server serve.test_qwen4_protocol`.
Cubren el presupuesto, los guardas, el protocolo de texto, el límite de contexto y la API HTTP con un proceso simulado.

Verificación en GPU real (9-dic-2026, `systemctl --user start qwen4-fast.service`, smoke por
HTTP y parada limpia después): 4 prompts en español sin thinking → 200, **0 CJK**;
`reasoning_budget_tokens=24` con `max_tokens=4096` → reasoning de ~24 tokens (76 chars),
`finish_reason=stop`, respuesta completa de 4.983 chars, journal:
`reasoning budget 24 reached; closed <think> and continued answering`;
budget inválido → 400 sin generar; `presence_penalty=1.5` → logueado como ignorado (efectivo 0.0).

## 5. Follow-ups (no hechos, y por qué)

1. **Ban CJK en el sampler** (el fix de verdad, ~2%): requiere pasar una máscara de tokens
   prohibidos a `engine_iq.cu` y saltear esas filas en los kernels `argmax` de `lm_head` y en
   el top-16 del drafter, recompilar y re-medir paridad/velocidad en GPU. Hacerlo a ciegas
   desde el wrapper no es posible (el protocolo `REQ` actual no lleva sampling).
   Solo vale la pena si el log del §4 muestra fugas reales en tráfico de agentes.
2. **Alternar entre sesiones largas.** Desde el 12 de diciembre el motor conserva
   [un prefijo por proceso](AUDITORIA.md#qwen4-prefijos-compartidos). Una solicitud
   que lo invalida obliga a volver a procesar la entrada. Para conservar varias
   sesiones se podría (a) almacenar varias copias de KV y del estado recurrente, o
   (b) evaluar **Strata** (fork `alesha-pro/Strata`, público) como motor Qwen4 en
   esta misma 1×3090: IQ3_XXS/IQ4_XS (no Q8), KV int8 256K–512K, caché de conversaciones con
   `--conversation-cache-min-tokens 4096`, `--mtp-draft-vocab` latin, y en su
   `terminal/serve`: `reasoning_budget_tokens` + `reasoning_loop_recovery: recover` nativos,
   forzando `presence_penalty=0.0` + wrapper `logit_bias` anti-CJK como Sharker.
   Recomendación: A/B con el mismo prompt de ~200K contra `qwen4_fast_iq` (TTFT del segundo
   turno con parking vs. re-prefill) antes de tocar el servicio `qwen4-fast` — no migrar a ciegas.
