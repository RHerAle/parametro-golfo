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
- **Fase 2, QAT a TQ2_0. Pendiente.** Un ajuste fino aparte, fuera del presupuesto del concurso, que dejará ternarias las matrices alineadas. De esta fase ya están el cuantizador, la exportación ternaria y sus tests (`tq2_qat.py`). Faltan el script que la lanza y la destilación. <!-- fuente: tq2_qat.py; tests/test_unamuno_v3.py; decisión del dueño del proyecto -->

**Nada de esto se ha ejecutado en GPU.** El BPB, la VRAM, los tok/s y las horas del run están sin medir. <!-- fuente: solo se han ejecutado los tests de CPU de tests/test_unamuno_v3.py -->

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
python -m pytest -q -m "not slow" experimentos/unamuno-v3/tests   # 13 tests
python -m pytest -q -m slow experimentos/unamuno-v3/tests         # 2 tests: auditoría de FLOPs de los dos presets
```

En una RTX 5090 de 32 GB, con el repositorio copiado en `$W/pg` (por defecto `W=/workspace/unamuno-v3`). Estos scripts están sin ejecutar: <!-- fuente: vast/setup.sh, vast/comun.sh; solo comprobados con bash -n -->

```bash
bash pg/experimentos/unamuno-v3/vast/setup.sh            # venv con torch cu130 y tokenizador oficial en $W/cache
bash pg/experimentos/unamuno-v3/vast/medir.sh e32        # puerta de GPU, tests, VRAM y tok/s con micro-lotes de 8 y 4
bash pg/experimentos/unamuno-v3/vast/run_full.sh e32     # run completo; MICRO_OVERRIDE=4 delante si 8 no cabe
```

- `setup.sh` crea `$W/venv` y deja el tokenizador en `$W/cache`. Las 500.000 filas (shard 0) las descarga y comprueba `train_w7.py` la primera vez que entrena. <!-- fuente: vast/setup.sh; train_w7.py, open_shard0_prefix y SHARD_SHAS -->
- `medir.sh` ejecuta primero `check_gpu.py`, que compara el camino rápido (BF16, `F.grouped_mm`) con el camino FP32 por experto, y los tests rápidos. Después entrena 40 pasos por micro-lote y escribe una línea con s/paso, tok/s, VRAM pico y horas proyectadas. <!-- fuente: vast/medir.sh; vast/check_gpu.py -->
- `run_full.sh` entrena en segundo plano, guarda `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100` (EMA) y `ck_100_raw` (sin EMA) en `runs/full_e32/`, y evalúa los cinco cortes con el examen oficial y `batch_size 2`. Si el entrenamiento se cae, reanuda desde `_resume/state.pt`, que se guarda cada 10 minutos. El estado se lee en `runs/full_e32/ESTADO`. <!-- fuente: vast/run_full.sh; vast/comun.sh, evaluar_ck; train_w7.py, save_snapshot -->

La receta es la de alberti-v4: `--ademamix`, `--ema-rate 0.0020`, semilla 101, batch 64 y las primeras 500.000 filas del shard 0 en orden. <!-- fuente: vast/comun.sh, función entrenar -->

## De dónde sale cada fichero

| Fichero | Origen | Cambios |
|---|---|---|
| `modeling_w7.py` | alberti-v4, [Iznardo/parametro-golfo@f2c477a](https://github.com/Iznardo/parametro-golfo/commit/f2c477a5346bbe77d010d7d870e1c80c0052278c) | presets `unamuno_v3_*`, cuantizador opcional (`tq2_qat`) y mHC opcional de unamuno-v2 (`mhc_streams`, apagado) |
| `optim_w7.py` | alberti-v4 | el de unamuno-v2, sin cambios |
| `flops_audit_w7.py` | alberti-v4 | coste del cuantizador cuando está activo |
| `train_w7.py` | alberti-v4 | presets nuevos y flags `--tq2-start` y `--tq2-full` |
| `tq2_qat.py` | cuantizador de RHerAle/ternary, `src/quant_group256.py` en 55022e3 | calendario de `lam`, exportación y auditoría |
| `tests/referencia_alberti_v4/` | alberti-v4, sin tocar | copia de referencia para comparar bit a bit |
| `tests/test_unamuno_v3.py`, `vast/` | nuevos | |

El código de Iznardo y el de RHerAle/ternary se publican bajo Apache-2.0, igual que este. Con los anchos de alberti-v4 y el cuantizador apagado, el modelo sigue siendo alberti-v4 bit a bit; lo comprueba `test_mhc1_bit_identical_to_alberti_v4`. <!-- fuente: cabeceras de modeling_w7.py y tq2_qat.py; LICENSE del repositorio y de RHerAle/ternary; tests/test_unamuno_v3.py -->
