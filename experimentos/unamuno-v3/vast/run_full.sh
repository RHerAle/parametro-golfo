#!/usr/bin/env bash
# Run completo en segundo plano con ck_010/025/050/075/100 (+ ck_100_raw sin EMA), reintentos reanudando
# desde _resume/state.pt y, al terminar, evaluación oficial de los cinco cortes con evaluar_ejecucion.py.
# El estado de reanudación guarda el paso y el calendario ternario (inicio, fin, pasos totales): lam es función
# del paso, así que tras reanudar sigue donde iba; train_w7.py se niega a reanudar con otro calendario.
# Uso: bash pg/experimentos/unamuno-v3/vast/run_full.sh [e32|e64]      Estado en runs/full_<preset>/ESTADO
set -euo pipefail
PRESET=${1:-e32}
source "$(dirname "$0")/comun.sh"
FILAS=$(filas_de FULL "$PRESET")
OUT=runs/full_$PRESET
mkdir -p "$OUT"
setsid nohup bash -c "
  source $EXP/vast/comun.sh
  echo TRAIN > $OUT/ESTADO
  for intento in 0 1 2; do
    entrenar $PRESET $FILAS $OUT 10,25,50,75,100 --save-raw-ck100 >> $OUT/run.log 2>&1 && break
    echo \"\$(date -u +%FT%TZ) intento \$intento falló\" >> $OUT/run.log
  done
  [ -f $OUT/resumen.json ] || { echo TRAIN_FALLA > $OUT/ESTADO; exit 1; }
  echo EVAL > $OUT/ESTADO
  (cd pg && \"\$PY\" evals/bpb_heldout/tools/evaluar_ejecucion.py \"$W/$OUT\" --salida \"$W/runs/eval_full_$PRESET\" \
     --model-args-extra trust_remote_code=True --batch-size \${EVAL_BATCH:-2} --device cuda:0) > $OUT/eval.log 2>&1 \
    && echo HECHO > $OUT/ESTADO || echo EVAL_FALLA > $OUT/ESTADO
" > /dev/null 2>&1 < /dev/null &
echo "lanzado pid $! -> $OUT/run.log"
