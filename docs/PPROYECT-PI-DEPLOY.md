# Despliegue local: pproyect-pi + Qwen4 35B A3B + hyperfactor-ipr

Configuración exacta del stack de inferencia local que corre en esta máquina (Ryzen 5 3600, 32 GB RAM, RTX 3090 24 GB).

## 1. Servicio systemd: `pproyect-pi.service`

Archivo: `~/.config/systemd/user/pproyect-pi.service`

```ini
[Unit]
Description=Pi local Qwen4 pproyect (GPU bajo demanda)
[Service]
WorkingDirectory=%h/.local/share/pproyect-pi
ExecStart=/usr/bin/node server.mjs
Restart=on-failure
RestartSec=5
NoNewPrivileges=yes
UMask=0077
LimitCORE=0
TimeoutStopSec=5
[Install]
WantedBy=default.target
```

El servicio viejo `qwen4-fast.service` (puerto 18000, Python/uv) está **failed/detenido**. El activo es el Node.js en `127.0.0.1:18041`.

## 2. Agente Pi (`~/.pi/agent/`)

### `models.json`
```json
{
  "providers": {
    "pproyect": {
      "baseUrl": "http://127.0.0.1:18041/v1",
      "api": "openai-completions",
      "apiKey": "72a7caaaefe6e7880c7a772cdc58b2c755f08a0bf5c9f61455762caddd61b5b6",
      "models": [
        {
          "id": "qwen4-35b-a3b-local",
          "name": "Qwen4 35B A3B · pproyect local",
          "reasoning": true,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 122880,
          "maxTokens": 8192,
          "compat": {
            "supportsStore": false,
            "supportsDeveloperRole": false,
            "maxTokensField": "max_tokens"
          }
        }
      ]
    }
  }
}
```

### `settings.json`
```json
{ "defaultThinkingLevel": "medium" }
```

### `auth.json`
```json
{ "maya": { "type": "api_key", "key": "local" } }
```

### Variables de entorno de sesión
```
PI_CODING_AGENT=true
PI_REASONING_LEVEL=high
PI_PROVIDER=pproyect
PI_MODEL=qwen4-35b-a3b-local
```

## 3. Flags del motor `qwen4_fast_iq` (los arma `engine.mjs`)

Binario: `~/Projects/pproyect/third_party/qwen4_fast/qwen4_fast_iq`

```
qwen4_fast_iq
  --model    ~/bench-inkling/models/qwen4-heretic-v3-gsq/qwen4_heretic_v3_gsq_iq3xxs.q4iq
  --ple-gguf ~/bench-inkling/models/qwen4_iq_abliterated/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf
  --ple-io   uva            (si MemAvailable >= 14 GiB; si no, mmap)
  --dflash   ~/bench-inkling/models/qwen4_iq_abliterated/dflash2_q4.q4iq
  --max-seq  122880
  --kv       int8
  --stop-ids 248044,248046
  --prefix-cache-min-tokens 4096
  --mode     serve
  --ban-mask ~/.local/share/pproyect-pi/qwen4_cjk_mask.bin   (31040 bytes, si existe)
```

### Gates de arranque (en `engine.mjs`)
- `MemAvailable >= 6 GB`
- Ningún otro motor activo (`qwen4_fast_iq|llama-server|maya-ik2|ollama|vllm`)
- `VRAM libre >= 19000 MiB` (nvidia-smi)
- Límite de salida: `min(8192, pedido, 122880 - contexto - 8)`

### Presupuesto de razonamiento
- `off`: sin budget
- `low`: 512 tokens
- `medium`: 1024 tokens
- `high`: 2048 tokens
- Si el contexto restante es <= 4096, se fuerza `effort=off`.

## 4. hyperfactor-ipr (MCP para mr.robot)

Framework compilado en `/home/paolozky/.t3/projects/hermes-mr-robot/hyperfactor-ipr`.

Servidor MCP registrado para el proyecto `mr.robot`:
```json
{
  "command": "python3",
  "args": ["-B", "/home/paolozky/.t3/projects/hermes-mr-robot/hyperfactor-ipr/python/hyperfactored_mcp.py"],
  "enabled": true
}
```

Expone 5 tools: `sc_audit_10k`, `sc_abstract_prove`, `sc_shard_blueprint`, `sc_splice_verify`, `sc_superopt_crystal`.

CUDA compilado con `nvcc -ccbin g++ -arch=sm_86` (RTX 3090). Lean 4.37.1 verificado (24 módulos, 0 sorry).
