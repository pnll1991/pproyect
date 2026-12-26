# Colab H100 (80 GB) — Mejoras #4 y #5 para `pproyect` (Qwen4-35B-A3B + DFlash2)

Paquete listo para subir y ejecutar en **Google Colab con GPU NVIDIA H100 (80 GB VRAM)** sin ejecutar entrenamiento ni cuantización en la RTX 3090 local.

## Contenido

| Archivo | Mejora | Objetivo | Artefacto de salida |
|---|---|---|---|
| [`01_lora_imatrix_q4iq.ipynb`](./01_lora_imatrix_q4iq.ipynb) | **#4** | LoRA liviano (tool-calling XML `<tool_call><function=...>` / JSON, TypeScript/Rust, español) sobre `Qwen4-35B-A3B`, merge de pesos, cuantización con `imatrix` (`IQ3_XXS` / `IQ3_S` / `IQ4_XS` ≤ 15,5 GB) y empaquetado a `.q4iq` con `pack_gguf_iq.py`. | `qwen4_35b_a3b_lora_iq3_xxs.q4iq` (≤ 15,5 GB) |
| [`02_dflash2_distill_q4iq.ipynb`](./02_dflash2_distill_q4iq.ipynb) | **#5** | Generación de trazas reales del modelo target (T3/Pi, TypeScript/Rust, español), destilación/fine-tuning del drafter **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`), evaluación de tasa de aceptación y empaquetado a `dflash2_q4.q4iq`. | `dflash2_q4.q4iq` (~165–403 MB) |
| [`data/imatrix_calib.txt`](./data/imatrix_calib.txt) | **#4** | Corpus de calibración sintético y sanitizado para `llama-imatrix` (Rust, TypeScript/Node, CUDA/C++, XML tool-calling, JSON estricto, logs systemd/Linux y español técnico). | Entrada de `01_lora_imatrix_q4iq.ipynb` |
| [`data/lora_toolcall_es.jsonl`](./data/lora_toolcall_es.jsonl) | **#4** | Dataset SFT (`{"messages":[...]}`) de tool-calling XML/JSON estricto, debugging Rust/TS, diagnóstico Linux y razonamiento conciso en español (`<think>`). | Entrada de `01_lora_imatrix_q4iq.ipynb` |
| [`data/dflash2_prompts.jsonl`](./data/dflash2_prompts.jsonl) | **#5** | Prompts sintéticos (`{"prompt":"..."}`) de flujos T3, código, diffs, tool-calls y español técnico para destilar `dflash2_q4.q4iq`. | Entrada de `02_dflash2_distill_q4iq.ipynb` |

> **Resolución de datasets en Colab**: ambos notebooks buscan primero un override opcional en Google Drive (`DRIVE_OUT_DIR/`), luego `data/...` local o del repo clonado (`{WORK_DIR}/pproyect/colab-h100/data/...`), y solo caen a semilla mínima de humo si no encuentran ninguno.

## Mezcla opcional con `aimar00/OpenFrontier-10K` y validación *held-out* (`01_lora_imatrix_q4iq.ipynb`)

En la celda de configuración de `01_lora_imatrix_q4iq.ipynb` podés activar o desactivar la mezcla con [`aimar00/OpenFrontier-10K`](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) (`config='default'`, `split='train'`):

- `USE_OPENFRONTIER_10K = True`: descarga el Parquet desde Hugging Face, filtra filas verificadas y limpias (sin errores de sandbox/vacías y dentro de `OPENFRONTIER_MAX_OUTPUT_TOKENS`), las normaliza a `messages` compatible con Qwen4 y las mezcla con `data/lora_toolcall_es.jsonl`.
- `OPENFRONTIER_SUBSETS`: lista de valores reales de la columna `domain` a incluir (por defecto `['terminal_code', 'engineering_swe', 'kernel', 'long_context']`; también disponibles `cyber`, `ml_math`, `ai_research`, `ai_ml_research`, `low_refusal_aligned`, `omniscience_cal`, `calibration_style`).
- `OPENFRONTIER_MAX_SAMPLES = 1500`: tope de ejemplos de OpenFrontier-10K mezclados en `train`.
- `VAL_SPLIT_RATIO = 0.1`: reserva un split *held-out* fijo de `lora_toolcall_es.jsonl` (mismo `SEED = 42`), evalúa `eval_loss` / perplejidad al final del entrenamiento y guarda `eval_metrics_openfrontier.json` o `eval_metrics_baseline.json` en Drive para comparar directamente `USE_OPENFRONTIER_10K = True` vs `False`.

## Requisitos previos en Google Colab

1. **Runtime**: `Entorno de ejecución → Cambiar tipo de entorno de ejecución → H100 GPU (80 GB VRAM)` + **RAM alta** (≥ 80 GB recomendados para merge + conversión GGUF).
2. **Google Drive**: ≥ 120 GB libres si guardás checkpoints intermedios y el GGUF/BF16, o ≥ 25 GB si exportás solo los `.q4iq` finales.
3. **Secrets de Colab** (ícono de llave en la barra izquierda, nunca hardcodeados en el notebook):
   - `HF_TOKEN`: token de Hugging Face con permiso de lectura para el modelo base y `RadixArk/Qwen4-35B-A3B-Dflash2`.
4. **Código de `pack_gguf_iq.py`**: ambos notebooks clonan `https://github.com/pnll1991/pproyect.git` (o usan la copia en Drive) para invocar `third_party/qwen4_fast/tools/pack_gguf_iq.py`.

## Tiempos estimados en H100 (80 GB)

| Notebook | Etapa | Tiempo estimado |
|---|---|---:|
| `01_lora_imatrix_q4iq.ipynb` | Descarga base + preparación dataset + LoRA (1–2 epochs, r=16) | 35–60 min |
| `01_lora_imatrix_q4iq.ipynb` | Merge BF16 + conversión GGUF + `llama-imatrix` + `llama-quantize` + `pack_gguf_iq.py` | 30–50 min |
| `02_dflash2_distill_q4iq.ipynb` | Generación de trazas target (256–512 prompts reales) | 15–30 min |
| `02_dflash2_distill_q4iq.ipynb` | Destilación/fine-tune DFlash2 + eval de aceptación + `pack_gguf_iq.py` | 20–40 min |

## Orden recomendado de ejecución

1. Ejecutar primero **`01_lora_imatrix_q4iq.ipynb`** (#4) y verificar que el `.q4iq` resultante pese **≤ 15,5 GB** para dejar margen al KV cache INT8 (512K) y a DFlash2 en los 24 GB de la RTX 3090.
2. Ejecutar luego **`02_dflash2_distill_q4iq.ipynb`** (#5) apuntando al modelo target actualizado (o al mismo modelo base si todavía no se activó el LoRA) para maximizar la tasa de aceptación especulativa.

## Descarga y activación en la RTX 3090 local (`pproyect-pi`)

Una vez exportados los artefactos desde Google Drive (o descargados manualmente) a tu máquina local:

```bash
# 1. Crear respaldo de los pesos actuales antes de probar
mkdir -p ~/Projects/pproyect/models/qwen4_iq/backup
cp -n ~/Projects/pproyect/models/qwen4_iq/*.q4iq ~/Projects/pproyect/models/qwen4_iq/backup/ 2>/dev/null || true

# 2. Copiar los artefactos descargados (ajustá las rutas de origen)
cp ~/Downloads/qwen4_35b_a3b_lora_iq3_xxs.q4iq ~/Projects/pproyect/models/qwen4_iq/
cp ~/Downloads/dflash2_q4.q4iq ~/Projects/pproyect/models/qwen4_iq/dflash2_q4_distilled.q4iq

# 3. Verificar tamaños (target <= 15.5 GB)
ls -lh ~/Projects/pproyect/models/qwen4_iq/
```

### Prueba directa antes de tocar `pproyect-pi`

Detené temporalmente el servicio si está usando la GPU y probá los pesos nuevos con `serve/qwen4_fast_server.py`:

```bash
systemctl --user stop pproyect-pi.service

cd ~/Projects/pproyect
source .venv/bin/activate
python serve/qwen4_fast_server.py \
  --model "$PWD/models/qwen4_iq/qwen4_35b_a3b_lora_iq3_xxs.q4iq" \
  --dflash "$PWD/models/qwen4_iq/dflash2_q4_distilled.q4iq" \
  --max-seq 524544 \
  --kv int8 \
  --prefix-cache-min-tokens 4096 \
  --reasoning-budget-tokens 8192
```

En otra terminal, verificá salud, modelos y una llamada de prueba (incluyendo tool-calling XML y español):

```bash
curl -fsS http://127.0.0.1:18000/health
curl -fsS http://127.0.0.1:18000/v1/models
```

Cuando confirmes paridad, velocidad y tasa de aceptación, reemplazá los nombres definitivos que usa `pproyect-pi` (o actualizá su configuración en `~/.local/share/pproyect-pi/`) y reiniciá el servicio:

```bash
systemctl --user restart pproyect-pi.service
systemctl --user status pproyect-pi.service --no-pager
```
