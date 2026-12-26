# Softspace 480K en Qwen4 local (RTX 3090)

Mejoras de contexto largo aplicadas al Qwen4 Heretic Q4_0 vía `softspace-local-ai` (fork: `pnll1991/softspace-local-ai`, commit `dbab43e`).

## Antes vs ahora

| Aspecto | Antes (pproyect base) | Ahora (softspace + bucle + streams) |
|---|---|---|
| Contexto real | Ventana fija: máx. 4.160 posiciones por consulta; tabla KV hasta 2²⁰ | Atención causal completa sobre 480.000 tokens (296.405.299.200 pares), direccionamiento 64 bits hasta 2⁴⁰ |
| Recall Jacarandá | 1/3 a 2.587 y 5.272 tokens (solo nombre) | 3/3 a 2.587, 5.272, 20.480 y 480.000 tokens |
| KV | En GPU/RAM, limitado | Streaming NVMe por capas: 2,76 GB para 480K, 0 swap, 56,88 MiB fijo en GPU |
| VRAM | ~4.360 MiB modelo + ventana | 3.246 MiB pico |
| Velocidad | 7.531 tok/s (91 tokens); 4.409 tok/s (65.536 prefill) | 1.264 tok/s decode a 480K; prefill 26 min 38 s |
| Atención | Dispersa, 2 páginas por grupo, se quedaba en página 5 | Bucle Looped Weight-Space programado por Qwen4: páginas 5 y 6, 3.492.222 descriptores, −98,39% de pares |
| Capas | Secuencial | 10 streams CUDA paralelos, speedup 1,234× |

## Métricas de la corrida de 480K

- Prefill: 1.598,087 s (~26,6 min) · Decode: 20,571 s a 1,264 tok/s
- Pares causales: 296.405.299.200 (prefill) + 17.095.520 (decode)
- VRAM pico: 3.246 MiB · KV GPU: 56,88 MiB · KV NVMe: 2.765.168.640 bytes · Swap: 0
- Bucle: 7.467 descriptores (prefill), 7.468 (decode); 10 capas recuperaron páginas 5 y 6
- Speedup: 1,234× vs secuencial
- Respuesta: «La encargada del proyecto Jacarandá es Inés Rojas y la entrega será en Mendoza el 17 de abril»

## Componentes

- `--full-kv-stdin DIR N`: direccionamiento 64 bits, streaming NVMe del KV por capas, atención causal completa.
- Looped Weight-Space (arXiv 2612.41432): Qwen4 programó pesos BF16 de las diez normas de atención y una matriz recurrente de búsqueda; el selector de páginas en CPU pasó el recall de 1/3 a 3/3.
- 10 streams CUDA con precarga paralela de KV y sincronización por eventos.
- `scripts/qwen4-noswap.sh`: scope systemd `MemorySwapMax=0`.

## Reproducción

`/home/paolozky/Projects/softspace-local-ai/bin/logs/repro.md` (secciones 88, 154, 271, 425, 492). Pesos: `~/bench-inkling/models/qwen4-heretic-softspace`. Servidor `qwen4_fast` en 127.0.0.1:18041 intacto.