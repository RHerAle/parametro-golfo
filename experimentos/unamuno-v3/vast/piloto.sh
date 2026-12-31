#!/usr/bin/env bash
# Piloto: ~5 % del presupuesto con el calendario ternario completo comprimido (mismas fracciones: lam = 0
# hasta el 20 % de los pasos, rampa hasta el 25 %, lam = 1 después). Guarda ck_100 (EMA de los pesos latentes,
# cuantizada) y ck_100_raw (pesos latentes sin EMA, cuantizados) y evalúa los dos con el examen oficial.
# En tan pocos pasos la EMA (alpha = max(1/paso, 0,002)) es casi la media de todo el run, así que la lectura
# principal es ck_100_raw.
# Uso:  setsid nohup bash pg/experimentos/unamuno-v3/vast/piloto.sh [e32|e64] > runs/piloto.log 2>&1 &
set -uo pipefail
source "$(dirname "$0")/comun.sh"
PRESET=${1:-e32}
mkdir -p runs
out=runs/piloto_$PRESET
if [ ! -f "$out/resumen.json" ]; then
  for intento in 0 1 2; do  # train_w7.py reanuda desde $out/_resume/state.pt
    entrenar "$PRESET" "$(filas_de PILOTO "$PRESET")" "$out" 100 --save-raw-ck100 >> "$out.log" 2>&1 && break
    echo "$(date -u +%FT%TZ) piloto $PRESET falló (intento $intento)" >> runs/piloto_errores.log
  done
fi
[ -f "$out/resumen.json" ] || { echo "PILOTO_FALLA $PRESET"; exit 1; }
for ck in ck_100_raw ck_100; do
  ev=runs/eval_piloto_${PRESET}_$ck
  [ -f "$ev.ok" ] && continue
  evaluar_ck "$W/$out/$ck" "$W/$ev" > "$ev.txt" 2>&1 && touch "$ev.ok" || { echo "EVAL_FALLA $PRESET $ck ($ev.txt)"; exit 1; }
done
for ck in ck_100_raw ck_100; do
  echo "== $PRESET $ck"; tail -n 12 "runs/eval_piloto_${PRESET}_$ck.txt"
  "$PY" -c "import json; a=json.load(open('$out/$ck/tq2_audit.json')); print({k: a[k] for k in ('lam','matrices_ternarias','pct_ternario_matrices_sin_tablas','mib_expertos_tq2_0')})"
done
"$PY" -c "import json; r=json.load(open('$out/resumen.json')); print({k: r[k] for k in ('tokens','filas_repetidas','horas_gpu','tokens_por_s','vram_max_gb','tq2')}, r['budget_run']['flops_reported'])"
echo PILOTO_OK
