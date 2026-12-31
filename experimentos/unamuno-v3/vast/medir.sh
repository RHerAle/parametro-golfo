#!/usr/bin/env bash
# Mide VRAM pico y tok/s de un preset con micro-lotes de 8 y de 4 (40 pasos, sin checkpoints) y proyecta las
# horas del run completo. Se mide con lam = 1 desde el primer paso (--tq2-start 0 --tq2-full 0), que es el
# caso caro: cuantizador activo en todas las matrices elegibles. Antes: puerta de GPU y tests de CPU.
# Uso: bash medir.sh [e32|e64] [micros]        p. ej.  bash medir.sh e32 "8 4"
set -uo pipefail
source "$(dirname "$0")/comun.sh"
PRESET=${1:-e32}
"$PY" "$EXP/vast/check_gpu.py" || { echo "CHECK_GPU FALLA: no lances el run"; exit 1; }
"$PY" -m pytest -q -m "not slow" "$EXP/tests" -p no:cacheprovider || { echo "TESTS FALLAN"; exit 1; }
mkdir -p runs
pasos_full=$(($(filas_de FULL "$PRESET") / BATCH))
for micro in ${2:-8 4}; do
  out=runs/medir_${PRESET}_m$micro; rm -rf "$out"
  MICRO_OVERRIDE=$micro PREFIJO="timeout 1800" entrenar "$PRESET" $((BATCH * 40)) "$out" "" \
    --tq2-start 0 --tq2-full 0 > "$out.log" 2>&1
  echo "rc=$?" >> "$out.log"
  "$PY" - "$PRESET" "$micro" "$out.log" "$pasos_full" "$BATCH" <<'PY'
import json, sys
preset, micro, log, pasos, batch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
recs = [json.loads(l) for l in open(log) if l.startswith('{"step"')]
if len(recs) < 4 or recs[-1]["step"] != 40:
    print(f"{preset} micro={micro:>2s} FALLA ({open(log).read().strip().splitlines()[-2:]})"); sys.exit()
a, b = recs[2], recs[-1]  # paso 3 (ya compilado) -> paso 40
assert b["tq2_lam"] == 1.0, b
s = (b["sec"] - a["sec"]) / (b["step"] - a["step"])
print(f"{preset} micro={micro:>2s} lam=1 {s:6.2f} s/paso {batch * 1000 / s:9.0f} tok/s  VRAM {b['vram_gib']:5.2f} GiB  "
      f"run completo ~{s * pasos / 3600:5.2f} h ({pasos} pasos)")
PY
done
