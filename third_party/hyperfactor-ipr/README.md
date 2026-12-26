# hyperfactor-ipr — fix SoftPairWarp (v1.0.1 Zenodo 25549668)

El zip original de hyperfactor-ipr v1.0.1 tiene un bug: `python/softwarp_dataloader.py`
importa `SoftPairWarp` desde `softdeck.py`, pero esa clase no existe en el framework.

## Fix aplicado en `softdeck.py`

1. **`SoftPairWarp`** (clase nueva): muestreo estratificado de pares `(lhs, rhs, tier)`
   sobre múltiples `SoftDeck128` (espacio de pares 10^30+), con:
   - `draw_batch_i64_ptr` / `shard_batch_i64_ptr` (zero-copy a punteros ctypes int64)
   - `reweight_remaining` (re-weight mid-epoch O(B))
   - `reshard` (elástico world_size)
   - `index_of(tier, lhs, rhs)` O(1)
   - Checkpoint HWM1 frame `SPW1` (magic + cursor + tiers A,B + weights + MAC XOR-fold)
     con rechazo de tamper 1-bit.

2. **`SoftWarp`** (métodos nuevos que el dataloader esperaba):
   - `draw_batch_i64_ptr`, `shard_batch_i64_ptr`
   - `reweight_remaining`, `reshard`
   - `_caps_buf` guardado en `__init__` para re-init con nuevas weights.

## Verificación

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python python/demo_ml_dataloader.py
```

Resultado: demo 100T OK (0 dups, 128/128 tamper rejected, resume exacto),
`SoftWarpPairSampler`, `make_softwarp_dataloader` (DataLoader real de torch),
`SoftWarpHFAdapter`, checkpoint HWM1 round-trip y reweight mid-epoch — todo pasa.

Pendiente menor: `benchmark_hf_v3_publication.py` requiere `clang` (no instalado).
