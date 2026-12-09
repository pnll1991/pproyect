#!/bin/bash
# Uranus: Maya-S v2 from the v1 calibration statistics - quantize, pack, then KL against the FP8 reference.
#   setsid nohup bash run_v2.sh > quant/run_v2.log 2>&1 &
set -u
# Workspace layout (override any of these): MAYA_WS = repo root (default: derived from this script),
# Q = quant work dir (default $MAYA_WS/quant), PY = python with torch/numpy (default $MAYA_WS/.venv/bin/python),
# FP8_DIR = official FP8 checkpoint dir (default $MAYA_WS/models/glm53-fp8), REF = reference GGUF.
MAYA_WS="${MAYA_WS:-$(cd "$(dirname "$0")/../.." && pwd)}"
Q="${Q:-$MAYA_WS/quant}"
SRC="$MAYA_WS"
PY="${PY:-$MAYA_WS/.venv/bin/python}"
OUT=$Q/maya-s-v2
N=GLM-5.3-Flash-Maya-S-v2-IQ2_XXS
REF="${REF:-$MAYA_WS/models/glm53-iq1s/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf}"   # tensor names and order only
cd $SRC/tools/maya_quant
if [ ! -f $OUT/quantized.ok ]; then
  echo "$(date +%T) quantizing"
  mkdir -p $OUT
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u quantize.py --fp8 "${FP8_DIR:-$MAYA_WS/models/glm53-fp8}" --stats $Q/stats \
      --ref $REF --recipe recipes/maya-s-v2.json --out $OUT/$N.gguf --gptq \
      --name "GLM-5.3-Flash Maya-S v2" --quantized-by peasantsmith || { echo "$(date +%T) quantize failed"; exit 1; }
  touch $OUT/quantized.ok
fi
if [ ! -f $OUT/pack/index.txt ]; then
  echo "$(date +%T) packing"
  cd $SRC
  MAYA_GGUF_PY=$SRC/build/_deps/strata_llamacpp-src/gguf-py $PY tools/iq_pack.py --gguf $(ls $OUT/$N-00001-of-*.gguf) \
      --out $OUT/pack --compat-bf16 || { echo "$(date +%T) pack failed"; exit 1; }
  cp "$MAYA_WS/models/glm53-iq1s/pack/expert_prior.txt" "$MAYA_WS/models/glm53-iq1s/pack/expert_counts.txt" $OUT/pack/
fi
du -sh $OUT
cd $SRC/tools/maya_quant
echo "$(date +%T) KL vs FP8"
$PY -u kl_eval.py --pack $OUT/pack --eval $Q/eval.npy --ref $Q/stats/ref_topk.npz --seqs 0,3,6,9,12,15,18,21 --len 1024
echo "$(date +%T) DONE"
