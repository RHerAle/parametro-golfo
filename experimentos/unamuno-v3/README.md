# unamuno-v3: alberti-v4 con anchos alineados a TQ2_0

unamuno-v3 usa la receta de **alberti-v4**, de [@Iznardo](https://github.com/Iznardo) ([PR #193](https://github.com/cervanteslabs/parametro-golfo/pull/193)), y cambia tres anchos para que toda matriz del núcleo (atención, expertos y experto compartido) tenga una entrada múltiplo de 256. Ese es el tamaño de bloque de `TQ2_0`, el formato ternario de `llama.cpp`, que guarda los pesos en bloques de 256 con una escala por bloque. Los anchos los propuso el análisis previo del proyecto. <!-- fuente: modeling_w7.py, cabecera y make_w7_config; RHerAle/ternary README.md, l. 15; anchos: indicación del dueño del proyecto -->

| | alberti-v4 (`alberti_v4_b`) | `unamuno_v3_e32` | `unamuno_v3_e64` |
|---|---:|---:|---:|
| Dimensión Q de la atención | 384 | 512 | 512 |
| Ancho de cada experto MoE | 320 | 256 | 256 |
| Ancho del experto compartido | 576 | 512 | 512 |
| Expertos por capa (top-3) | 64 | 32 | 64 |

El resto no cambia: `d = 512`, 18 capas, `head_dim` 64, 2 cabezas KV, y la receta de entrenamiento de alberti-v4. <!-- fuente: modeling_w7.py, make_w7_config, presets alberti_v4_b y unamuno_v3_*; vast/comun.sh, función entrenar -->

El trabajo tiene dos fases: <!-- fuente: decisión del dueño del proyecto -->

- **Fase 1, entrenamiento float.** Es el run del concurso: el modelo se entrena entero en float dentro del tope de 3 × 10¹⁷ FLOPs. El código, los tests y los scripts de esta carpeta están preparados para lanzarla. Se entrena `unamuno_v3_e32`. <!-- fuente: train_w7.py (cuantizador apagado salvo --tq2-start y --tq2-full); vast/run_full.sh; decisión del dueño del proyecto -->
- **Fase 2, QAT a TQ2_0.** Un ajuste fino aparte, fuera del presupuesto del concurso, que deja ternarias las matrices alineadas. Parte del `ck_100_raw` float de la fase 1 y lo usa también como profesor. El código (`qat_tq2.py`, `tq2_qat.py`), sus tests y el script `vast/qat_tq2.sh` están escritos; la fase no se ha ejecutado. <!-- fuente: qat_tq2.py; tq2_qat.py; tests/test_unamuno_v3.py; vast/qat_tq2.sh; decisión del dueño del proyecto -->

**Esta carpeta todavía no recoge ninguna medida de GPU.** El BPB, la VRAM, los tok/s y las horas de las dos fases están sin medir. <!-- fuente: aquí solo se han ejecutado los tests de CPU de tests/test_unamuno_v3.py -->

## Presupuesto de la fase 1

Las cifras salen de `tests/test_unamuno_v3.py::test_full_run_flops_within_cap` y de `test_tq2_alignment_audit`, con batch 64, micro-lotes de 8, contexto de 1.000 tokens y 500.000 filas distintas como máximo (el resto se repite desde la primera). Los FLOPs declarados son el máximo entre `6·N·D` con los parámetros activos y la contabilidad extendida de alberti-v4. En los dos presets manda `6·N·D`. <!-- fuente: salida de pytest -q -s experimentos/unamuno-v3/tests; flops_audit_w7.py, audit_flops_w7; vast/plan.env -->

| | `unamuno_v3_e32` | `unamuno_v3_e64` |
|---|---:|---:|
| Parámetros totales | 488.033.046 | 639.322.902 |
| Parámetros activos | 61.926.038 | 62.220.950 |
| Pasos × batch | 12.489 × 64 | 12.430 × 64 |
| Tokens | 799.296.000 | 795.520.000 |
| Filas distintas / repetidas | 500.000 / 299.296 | 500.000 / 295.520 |
| 6·N·D con activos | 2,96983 × 10¹⁷ | 2,96988 × 10¹⁷ |
| Contabilidad extendida | 2,88140 × 10¹⁷ | 2,95399 × 10¹⁷ |
| **FLOPs declarados** | **2,96983 × 10¹⁷** | **2,96988 × 10¹⁷** |
| Margen hasta 3 × 10¹⁷ | 1,006 % | 1,004 % |

`train_w7.py` repite esta auditoría sobre el modelo real antes del primer paso y aborta si se pasa del tope. El test mide los FLOPs sobre una copia con 4 expertos y tablas hash pequeñas y suma de forma exacta la diferencia del router; esa medida sobre el modelo real en GPU está sin ejecutar. <!-- fuente: train_w7.py, run_training (audit_flops_w7 y ValueError); tests/test_unamuno_v3.py, _row_and_fixed_flops y _full_audit -->

## Fase 2: QAT a TQ2_0 con destilación

`qat_tq2.py` sigue la receta de [RHerAle/ternary](https://github.com/RHerAle/ternary) (`src/train_qat.py` y `src/distill_loss.py`) sobre este modelo: <!-- fuente: qat_tq2.py, cabecera; RHerAle/ternary src/train_qat.py y src/distill_loss.py en 55022e3 -->

- **Alumno y profesor.** El alumno arranca con los pesos de `ck_100_raw` (sin EMA) y el cuantizador montado. El profesor es ese mismo checkpoint, congelado, y solo hace el forward (`no_grad`, autocast BF16 en GPU). <!-- fuente: qat_tq2.py, load_student_teacher y qat_step -->
- **Cuantizador.** `lam` sube en rampa lineal de 0 a 1 durante el primer 30 % de los pasos y luego vale 1. Los pesos que ve el forward son `(1 - lam)·W + lam·Q(W)`, con el gradiente pasando recto a `W`. <!-- fuente: qat_tq2.py, qat_step; tq2_qat.py, tq2_lambda y tq2_refresh -->
- **Pérdida.** `0,5·CE + 0,5·KL`, con la KL sobre los 64 tokens más probables del profesor más un cubo con el resto del vocabulario, a temperatura 1. Se calcula sobre la distribución final del modelo, la mezcla de sus 11 ramas, que es la que puntúa el examen. Sin dropout, sin Domain Annealing, sin pérdidas auxiliares y sin EMA. <!-- fuente: tq2_qat.py, mix_logprobs, topk_tail_kl y distill_loss -->
- **Datos.** Las primeras filas del dataset de la fase 1, en orden: 50 M de tokens por defecto, que con batch 64 son 781 pasos y 49.984.000 tokens. <!-- fuente: qat_tq2.py, run_qat; vast/plan.env, TOKENS_QAT; salida de test_qat_phase2_default_flops -->
- **Optimizador.** El de la fase 1 con el estado a cero (NorMuon en las matrices del núcleo y AdamW en el resto, sin AdEMAMix) y todas las tasas de aprendizaje multiplicadas por `--lr-scale`, 0,1 por defecto. Calentamiento del 5 % y coseno hasta 0,1 del pico, como en el fork. Esta tasa es una elección razonada y está sin medir. <!-- fuente: qat_tq2.py, build_qat_optim -->
- **Qué se congela.** Las tablas que se indexan por token o por hash (embeddings, MorphEmbed, Value Embeddings, memoria léxica y Engram) y los routers MoE. Se entrenan las matrices ternarias, a través de sus pesos latentes, y el resto de parámetros densos: cabezas de salida, proyecciones float, puertas, escalares, splines y convoluciones. <!-- fuente: tq2_qat.py, freeze_for_qat; tests/test_unamuno_v3.py, test_qat_phase2_distill_and_export -->

Al terminar exporta `ck_tq2`: en las matrices elegibles guarda `q.to(float16) * alpha_fp16` en float32, pone el cuantizador apagado en la config y escribe `tq2_audit.json`. `test_qat_phase2_distill_and_export` lo comprueba en un modelo diminuto: parte de un checkpoint float, cruza la rampa con destilación, reanuda a mitad, y verifica que cada bloque de 256 tiene como mucho `{-a, 0, +a}` con `a` representable en FP16 y que el checkpoint recargado da los mismos logits que el alumno en eval, con la tolerancia del redondeo de las escalas a FP16. <!-- fuente: qat_tq2.py, export_ck_tq2; tests/test_unamuno_v3.py, test_qat_phase2_distill_and_export -->

FLOPs que declara la fase 2 por defecto en `unamuno_v3_e32`, separados de los de la fase 1. Salen de `test_qat_phase2_default_flops`; `qat_tq2.py` los vuelve a medir sobre el modelo real antes del primer paso y los guarda en su `resumen.json`. <!-- fuente: salida de pytest -q -s experimentos/unamuno-v3/tests; qat_tq2.py, qat_flops y run_qat -->

| | Fase 2 de `unamuno_v3_e32` |
|---|---:|
| Pasos × batch (micro-lotes de 4) | 781 × 64 |
| Tokens | 49.984.000 |
| Alumno, contabilidad extendida (incluye optimizador y cuantizador) | 1,8053 × 10¹⁶ |
| Profesor, solo forward | 6,762 × 10¹⁵ |
| Destilación, elemento a elemento | 5,24 × 10¹³ |
| Regla N·D: 6 del alumno más 2 del profesor, con activos | 2,4762 × 10¹⁶ |
| **FLOPs declarados (el máximo)** | **2,4868 × 10¹⁶** |

El BPB de `ck_tq2`, la VRAM con alumno y profesor en la misma GPU, los tok/s y las horas están sin medir. `torch.compile` de la pérdida con destilación tampoco se ha ejecutado en GPU; `--no-compile` queda como alternativa. <!-- fuente: la fase 2 no se ha ejecutado; qat_tq2.py, build_parser -->

## Qué será ternario tras la fase 2

La regla es la de `classify_linear_for_group256` de [RHerAle/ternary](https://github.com/RHerAle/ternary), aplicada tal cual: entran las matrices lineales con entrada múltiplo de 256 y salida mayor de 64, y quedan fuera la cabeza de salida y los routers MoE. Cada experto se cuantiza como la matriz `[salida, entrada]` que es, con bloques de 256 a lo largo de la entrada. <!-- fuente: modeling_w7.py, classify_linear_for_group256, TQ2_EXCLUDED_NAMES y _route_moe; tq2_qat.py, _as_rows -->

Ternarias:

- En cada una de las 18 capas: `qkv`, `proj`, `shared_ffn.up`, `shared_ffn.down` y los expertos `w_up` y `w_down`. <!-- fuente: tests/test_unamuno_v3.py, test_tq2_alignment_audit -->
- Fuera del núcleo, seis matrices que la regla también admite: `delta_readout.q_proj`, `k_proj`, `val_proj` y `pred_proj`, `pointer` y `pointer_mid`. <!-- fuente: tests/test_unamuno_v3.py, test_tq2_alignment_audit, lista `extra` -->

En float:

- Por tener salida de 64 o menos: las puertas (`shared_gate`, `lex_gates`, `lex_mid_gates`, `lex_ple_gates`, `rosa_gate`, `rosa_mid_gate`, `mos_gate`, `delta_readout.gate_proj` y `write_proj`), `mos_q`, `lex_ple_down`, `router_in` y `router_out`. <!-- fuente: salida de test_tq2_alignment_audit con -s, motivo small_out_features_le_64 -->
- Por tener una entrada que no es múltiplo de 256: `engrams.*.k_proj` y `v_proj`, `lex_proj`, `lex_mid_proj`, `lex_ple_ups`, `morph_to_emb`, `morph_to_head` y `delta_readout.o_proj`. <!-- fuente: salida de test_tq2_alignment_audit con -s, motivo in_features_not_divisible_by_256 -->
- Por nombre: la cabeza de salida `head` y los routers MoE `layers.*.router`. <!-- fuente: modeling_w7.py, TQ2_EXCLUDED_NAMES -->
- Todo lo que no es una capa lineal: embeddings y tablas (tokens, MorphEmbed, Value Embeddings, memoria léxica, Engram, `mos_base`), convoluciones Canon, coeficientes de las splines y escalares. <!-- fuente: modeling_w7.py, _mount_tq2 (solo nn.Linear y expertos); tq2_qat.py, _table_param_names -->

| | `unamuno_v3_e32` | `unamuno_v3_e64` |
|---|---:|---:|
| Matrices ternarias | 1.230 | 2.382 |
| Elementos ternarios | 172.785.664 | 323.780.608 |
| Ternario, sobre elementos de matriz sin tablas ni embeddings | 93,84 % | 96,53 % |
| Ternario, contando tablas y embeddings | 35,43 % | 50,67 % |
| Expertos a 2,0625 bits por peso | 37,12 MiB | 74,25 MiB |

Son cifras de la arquitectura, calculadas por `tq2_audit` sin entrenar nada. <!-- fuente: salida de test_tq2_alignment_audit con -s; tq2_qat.py, tq2_audit -->

## Reproducir

En CPU, desde la raíz del repositorio. Se han ejecutado con torch 2.14.1 y transformers 4.57.6 en una máquina con 8 GB de RAM: <!-- fuente: ejecución de los tests en esta sesión -->

```bash
python -m pytest -q -m "not slow" experimentos/unamuno-v3/tests   # 15 tests
python -m pytest -q -m slow experimentos/unamuno-v3/tests         # 3 tests: FLOPs de la fase 1 (dos presets) y de la fase 2
```

En una RTX 5090 de 32 GB, con el repositorio copiado en `$W/pg` (por defecto `W=/workspace/unamuno-v3`). De estos scripts aquí solo se ha comprobado la sintaxis, con `bash -n`: <!-- fuente: vast/setup.sh, vast/comun.sh; bash -n sobre cada script -->

```bash
bash pg/experimentos/unamuno-v3/vast/setup.sh            # venv con torch cu130 y tokenizador oficial en $W/cache
bash pg/experimentos/unamuno-v3/vast/medir.sh e32        # puerta de GPU, tests, VRAM y tok/s con micro-lotes de 8 y 4
bash pg/experimentos/unamuno-v3/vast/run_full.sh e32     # run completo; MICRO_OVERRIDE=4 delante si 8 no cabe
bash pg/experimentos/unamuno-v3/vast/medir.sh qat e32    # opcional, con la fase 1 terminada: VRAM y tok/s de la fase 2
bash pg/experimentos/unamuno-v3/vast/qat_tq2.sh e32      # fase 2; MICRO_OVERRIDE=2 delante si 4 no cabe
```

- `setup.sh` crea `$W/venv` y deja el tokenizador en `$W/cache`. Las 500.000 filas (shard 0) las descarga y comprueba `train_w7.py` la primera vez que entrena. <!-- fuente: vast/setup.sh; train_w7.py, open_shard0_prefix y SHARD_SHAS -->
- `medir.sh` ejecuta primero `check_gpu.py`, que compara el camino rápido (BF16, `F.grouped_mm`) con el camino FP32 por experto, y los tests rápidos. Después entrena 40 pasos por micro-lote y escribe una línea con s/paso, tok/s, VRAM pico y horas proyectadas. <!-- fuente: vast/medir.sh; vast/check_gpu.py -->
- `run_full.sh` entrena en segundo plano, guarda `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100` (EMA) y `ck_100_raw` (sin EMA) en `runs/full_e32/`, y evalúa los cinco cortes con el examen oficial y `batch_size 2`. Si el entrenamiento se cae, reanuda desde `_resume/state.pt`, que se guarda cada 10 minutos. El estado se lee en `runs/full_e32/ESTADO`. <!-- fuente: vast/run_full.sh; vast/comun.sh, evaluar_ck; train_w7.py, save_snapshot -->

- `qat_tq2.sh` necesita `runs/full_e32/ck_100_raw`. Entrena en segundo plano, deja en `runs/qat_e32/` el checkpoint ternario `ck_tq2`, `run.log`, `log.jsonl`, `receta.json`, `resumen.json` y `ESTADO`, y evalúa `ck_tq2` con el examen oficial en `runs/eval_qat_e32/`. Reanuda desde `_resume/state.pt` y no repite un entrenamiento ni una evaluación ya terminados. Admite flags de `qat_tq2.py` detrás del preset, por ejemplo `--lr-scale 0.3`. <!-- fuente: vast/qat_tq2.sh; qat_tq2.py, run_qat -->
- `medir.sh qat` entrena 40 pasos de la fase 2 con micro-lotes de 4 y de 2, sin exportar, y escribe s/paso, tok/s, VRAM pico y horas proyectadas. Con `SRC_QAT=runs/full_e32/ck_010` delante sirve cualquier corte float. <!-- fuente: vast/medir.sh, modo qat -->

La receta de la fase 1 es la de alberti-v4: `--ademamix`, `--ema-rate 0.0020`, semilla 101, batch 64 y las primeras 500.000 filas del shard 0 en orden. <!-- fuente: vast/comun.sh, función entrenar -->

## De dónde sale cada fichero

| Fichero | Origen | Cambios |
|---|---|---|
| `modeling_w7.py` | alberti-v4, [Iznardo/parametro-golfo@f2c477a](https://github.com/Iznardo/parametro-golfo/commit/f2c477a5346bbe77d010d7d870e1c80c0052278c) | presets `unamuno_v3_*`, cuantizador opcional (`tq2_qat`) y mHC opcional de unamuno-v2 (`mhc_streams`, apagado) |
| `optim_w7.py` | alberti-v4 | el de unamuno-v2, sin cambios |
| `flops_audit_w7.py` | alberti-v4 | coste del cuantizador cuando está activo |
| `train_w7.py` | alberti-v4 | presets nuevos y flags `--tq2-start` y `--tq2-full` |
| `tq2_qat.py` | cuantizador y KL Top-K de RHerAle/ternary, `src/quant_group256.py` y `src/distill_loss.py` en 55022e3 | calendario de `lam`, exportación, auditoría y destilación sobre la mezcla de 11 ramas |
| `qat_tq2.py` | nuevo, con la receta de `src/train_qat.py` de RHerAle/ternary | fase 2 |
| `tests/referencia_alberti_v4/` | alberti-v4, sin tocar | copia de referencia para comparar bit a bit |
| `tests/test_unamuno_v3.py`, `vast/` | nuevos | |

El código de Iznardo y el de RHerAle/ternary se publican bajo Apache-2.0, igual que este. Con los anchos de alberti-v4 y el cuantizador apagado, el modelo sigue siendo alberti-v4 bit a bit; lo comprueba `test_mhc1_bit_identical_to_alberti_v4`. <!-- fuente: cabeceras de modeling_w7.py y tq2_qat.py; LICENSE del repositorio y de RHerAle/ternary; tests/test_unamuno_v3.py -->
