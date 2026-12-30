# Diagnóstico de transferencia, repetición y compatibilidad GGUF

Con `evals/bpb_heldout/tools/diagnostico_transferencia.py` y el orquestador `scripts/run_phase0_panel.py` complementamos el examen oficial v1.2 sin tocar su métrica ni el fichero `LEADERBOARD.md`. El objetivo es separar qué parte de la mejora en BPB viene de copiar secuencias ya vistas en la ventana, qué parte generaliza a texto nuevo fuera de dominio y cuánto penaliza cada arquitectura al cuantizarla a `TQ2_0` en `llama.cpp`.

## Qué mide la herramienta

En lugar de quedarse solo con el BPB ponderado global, la evaluación añade cuatro comprobaciones sobre los mismos 600 documentos congelados con `max_seq_len = 1000` y `prefix_token_id = 1`:

- Descomposición 2×2 por fuente y repetición de 3-gramas, es decir, separamos los bytes de `boletines_v0` y `persus_v1` según si el 3-grama actual ya apareció antes dentro de la ventana causal o si es nuevo. De esta forma podemos comprobar si una bajada de BPB sale sobre todo del copiado local o del modelado de lenguaje nuevo.
- Evaluación fuera de dominio en `FLORES-200` devtest sobre castellano, catalán, gallego y euskera, para ver si las ganancias en el examen se mantienen en texto paralelo ajeno a los boletines y a Wikipedia.
- Bootstrap pareado por estrato con 5000 réplicas y semilla `20261228`, usando los mismos índices de documentos para comparar dos modelos y sacar el intervalo de confianza del 95 % en cada lengua, fuente y partición.
- Auditoría estática de compatibilidad GGUF y `llama.cpp`, que revisa si el modelo es nativo en Hugging Face y si sus matrices lineales cumplen `in_features % 256 == 0`, calculando qué porcentaje caería al respaldo `Q4_0` en lugar de `TQ2_0`.

## Uso y pruebas

Primero ejecutamos la batería de pruebas de la herramienta y la suite del repositorio desde la raíz del clon:

```bash
python -m unittest discover -s tests -v
```

Para evaluar un modelo nativo de Hugging Face en local con `FLORES-200` y generar su informe en JSON utilizamos este comando:

```bash
python evals/bpb_heldout/tools/diagnostico_transferencia.py \
  --modelo <ruta_checkpoint_hf> \
  --repo . \
  --flores-dir <ruta_flores200_devtest> \
  --dtype fp16 \
  --batch-size 16 \
  --salida resultados/modelo.json
```

Si ya tenemos dos JSON generados y queremos comparar sus intervalos bootstrap pareados, lanzamos el modo de comparación directa:

```bash
python evals/bpb_heldout/tools/diagnostico_transferencia.py \
  --comparar-json resultados/a.json resultados/b.json \
  --replicates 5000 \
  --seed 20261228 \
  --salida resultados/bootstrap_a_vs_b.json
```

El orquestador `scripts/run_phase0_panel.py` fija los 11 modelos públicos a sus revisiones exactas de Hugging Face. Por defecto solo procesa los 4 modelos nativos; para incluir modelos con código propio en `auto_map` hace falta pasar `--include-custom` y conviene aislarlos con `--docker-image` sin acceso a red:

```bash
python scripts/run_phase0_panel.py --repo . --native-only --dtype fp16 --flores-dir <ruta_flores200_devtest>
python scripts/run_phase0_panel.py --repo . --include-custom --docker-image <imagen_eval> --flores-dir <ruta_flores200_devtest>
```

## Resultados en los 11 modelos públicos

En las cinco tablas siguientes recogemos la auditoría unificada medida en FP32 con ventana `max_seq_len = 1000` y `prefix_token_id = 1`. Como podemos comprobar, los dos modelos en cabeza lideran tanto en el examen como en `FLORES-200`, aunque presentan un fallback elevado a `Q4_0` si se llevan a `TQ2_0`.

### 1. BPB global, por lengua, por fuente y `FLORES-200`

| Modelo | Tipo | Decl. | Medido | ES | CA | GL | EU | Boletines | Wiki | FLORES-200 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | native | 1,1688 | 1,1688 | 1,0491 | 1,1735 | 1,2297 | 1,3424 | 0,9461 | 1,2178 | 1,3708 |
| `normuon-v4` | native | 1,0830 | 1,0830 | 0,9710 | 1,0818 | 1,1409 | 1,2505 | 0,8583 | 1,1325 | 1,2968 |
| `qwen3-muon-5080` | native | 1,0955 | 1,0955 | 0,9825 | 1,0945 | 1,1525 | 1,2655 | 0,8680 | 1,1454 | 1,3037 |
| `glm4-moe-32e` | native | 1,0238 | 1,0238 | 0,9210 | 1,0202 | 1,0776 | 1,1794 | 0,8014 | 1,0728 | 1,2399 |
| `loop-70m-pure` | custom | 1,0834 | 1,0832 | 0,9732 | 1,0825 | 1,1375 | 1,2497 | 0,8537 | 1,1335 | 1,2982 |
| `loop-74m-copy` | custom | 1,0584 | 1,0583 | 0,9515 | 1,0555 | 1,1122 | 1,2210 | 0,8343 | 1,1075 | 1,2901 |
| `lorca` | custom | 1,0235 | 1,0235 | 0,9212 | 1,0220 | 1,0759 | 1,1775 | 0,8005 | 1,0725 | 1,2515 |
| `lorca-suave` | custom | 1,0203 | 1,0203 | 0,9269 | 1,0137 | 1,0724 | 1,1618 | 0,7978 | 1,0691 | 1,2474 |
| `cauce-moe16` | custom | 1,0130 | 1,0130 | 0,9122 | 1,0078 | 1,0657 | 1,1669 | 0,7905 | 1,0619 | 1,2478 |
| `engram-moe-20m` | custom | 0,9430 | 0,9430 | 0,8602 | 0,9358 | 0,9904 | 1,0683 | 0,7254 | 0,9908 | 1,1799 |
| `machado` | custom | 0,9393 | 0,9393 | 0,8592 | 0,9302 | 0,9842 | 1,0638 | 0,7256 | 0,9863 | 1,1781 |

### 2. Descomposición 2×2 por fuente y repetición de 3-gramas

Observamos que los 3-gramas repetidos dentro de la ventana representan el 10,74 % de los bytes del examen, y también que modelos con copia dedicada como `loop-74m-copy`, `lorca` o `cauce-moe16` reducen mucho esa parte mientras `glm4-moe-32e` mantiene mejor resultado en `FLORES-200` que esos tres modelos:

| Modelo | % bytes rep3 | rep3 global | nov3 global | bol/rep3 | bol/nov3 | wiki/rep3 | wiki/nov3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 10,74 % | 0,3257 | 1,2704 | 0,2979 | 1,0978 | 0,3394 | 1,3062 |
| `normuon-v4` | 10,74 % | 0,2809 | 1,1797 | 0,2352 | 1,0043 | 0,3020 | 1,2161 |
| `qwen3-muon-5080` | 10,74 % | 0,2770 | 1,1942 | 0,2306 | 1,0177 | 0,2982 | 1,2306 |
| `glm4-moe-32e` | 10,74 % | 0,2610 | 1,1158 | 0,2181 | 0,9383 | 0,2810 | 1,1525 |
| `loop-70m-pure` | 10,74 % | 0,2543 | 1,1832 | 0,2023 | 1,0065 | 0,2779 | 1,2196 |
| `loop-74m-copy` | 10,74 % | 0,2226 | 1,1591 | 0,1808 | 0,9878 | 0,2413 | 1,1946 |
| `lorca` | 10,74 % | 0,2142 | 1,1211 | 0,1722 | 0,9481 | 0,2333 | 1,1570 |
| `lorca-suave` | 10,74 % | 0,2147 | 1,1175 | 0,1730 | 0,9447 | 0,2335 | 1,1532 |
| `cauce-moe16` | 10,74 % | 0,2142 | 1,1093 | 0,1722 | 0,9360 | 0,2332 | 1,1453 |
| `engram-moe-20m` | 10,74 % | 0,1972 | 1,0329 | 0,1549 | 0,8597 | 0,2163 | 1,0688 |
| `machado` | 10,74 % | 0,1971 | 1,0288 | 0,1578 | 0,8592 | 0,2149 | 1,0639 |

### 3. Auditoría GGUF y `llama.cpp`

De los 11 modelos auditados, solo `baseline`, `normuon-v4` y `glm4-moe-32e` son a la vez nativos en Hugging Face, compatibles con `llama.cpp` y libres de respaldo `Q4_0`:

| Modelo | Arquitectura | Nativo HF | `llama.cpp` | Params | Fallback Q4_0 | BF16 (MiB) | GGUF est. (MiB) | bpw est. |
|---|---|---|---|---:|---:|---:|---:|---:|
| `baseline` | `GPTNeoXForCausalLM` | sí | sí | 97 638 912 | 0,00 % | 186,23 | 28,10 | 2,414 |
| `normuon-v4` | `GPTNeoXForCausalLM` | sí | sí | 97 638 912 | 0,00 % | 186,23 | 28,10 | 2,414 |
| `qwen3-muon-5080` | `Qwen3ForCausalLM` | sí | sí | 76 862 720 | 74,07 % | 146,60 | 36,30 | 3,962 |
| `glm4-moe-32e` | `Glm4MoeForCausalLM` | sí | sí | 327 891 328 | 0,00 % | 625,40 | 83,81 | 2,144 |
| `loop-70m-pure` | `SotaLoopForCausalLM` | no | no | 69 811 886 | 0,00 % | 133,16 | 17,22 | 2,069 |
| `loop-74m-copy` | `SotaLoopForCausalLM` | no | no | 74 254 512 | 5,72 % | 141,63 | 19,56 | 2,209 |
| `lorca` | `Gen27ForCausalLM` | no | no | 97 641 562 | 73,02 % | 186,24 | 44,79 | 3,848 |
| `lorca-suave` | `Gen27ForCausalLM` | no | no | 97 641 562 | 73,02 % | 186,24 | 44,79 | 3,848 |
| `cauce-moe16` | `CauceMoELM` | no | no | 232 771 648 | 38,34 % | 443,98 | 83,73 | 3,018 |
| `engram-moe-20m` | `Sub1V8ForCausalLM` | no | no | 334 379 281 | 100,00 % | 637,78 | 180,07 | 4,517 |
| `machado` | `Gen27ForCausalLM` | no | no | 330 475 264 | 82,89 % | 630,33 | 161,78 | 4,107 |

### 4. Bootstrap pareado frente a `baseline`

En las dos tablas siguientes calculamos `Δ = referencia - modelo`, así que un valor positivo indica que el modelo comparado mejora a la referencia:

| Modelo | Δ ponderado [IC95] | Δ boletines | Δ wiki | Δ rep3 | Δ nov3 | Δ FLORES |
|---|---|---|---|---|---|---|
| `normuon-v4` | +0,0857 [+0,0843, +0,0872] | +0,0878 [+0,0843, +0,0914] | +0,0853 [+0,0838, +0,0869] | +0,0448 [+0,0408, +0,0481] | +0,0907 [+0,0890, +0,0924] | +0,0740 [+0,0721, +0,0759] |
| `qwen3-muon-5080` | +0,0733 [+0,0720, +0,0747] | +0,0780 [+0,0738, +0,0830] | +0,0724 [+0,0711, +0,0738] | +0,0487 [+0,0425, +0,0537] | +0,0762 [+0,0747, +0,0778] | +0,0671 [+0,0653, +0,0690] |
| `glm4-moe-32e` | +0,1449 [+0,1427, +0,1471] | +0,1447 [+0,1400, +0,1497] | +0,1450 [+0,1426, +0,1474] | +0,0647 [+0,0577, +0,0709] | +0,1546 [+0,1522, +0,1570] | +0,1309 [+0,1283, +0,1335] |
| `loop-70m-pure` | +0,0855 [+0,0841, +0,0871] | +0,0924 [+0,0878, +0,0982] | +0,0843 [+0,0830, +0,0858] | +0,0714 [+0,0636, +0,0779] | +0,0872 [+0,0855, +0,0890] | +0,0726 [+0,0706, +0,0746] |
| `loop-74m-copy` | +0,1104 [+0,1086, +0,1123] | +0,1118 [+0,1069, +0,1179] | +0,1103 [+0,1084, +0,1124] | +0,1031 [+0,0944, +0,1102] | +0,1113 [+0,1095, +0,1133] | +0,0807 [+0,0786, +0,0828] |
| `lorca` | +0,1452 [+0,1430, +0,1474] | +0,1456 [+0,1403, +0,1521] | +0,1453 [+0,1429, +0,1477] | +0,1115 [+0,1016, +0,1200] | +0,1493 [+0,1472, +0,1515] | +0,1193 [+0,1170, +0,1216] |
| `lorca-suave` | +0,1484 [+0,1463, +0,1506] | +0,1482 [+0,1430, +0,1546] | +0,1487 [+0,1464, +0,1511] | +0,1110 [+0,1012, +0,1193] | +0,1529 [+0,1507, +0,1554] | +0,1234 [+0,1212, +0,1257] |
| `cauce-moe16` | +0,1558 [+0,1536, +0,1580] | +0,1555 [+0,1504, +0,1619] | +0,1559 [+0,1535, +0,1583] | +0,1115 [+0,1015, +0,1199] | +0,1611 [+0,1589, +0,1634] | +0,1230 [+0,1207, +0,1254] |
| `engram-moe-20m` | +0,2258 [+0,2224, +0,2291] | +0,2207 [+0,2131, +0,2298] | +0,2270 [+0,2232, +0,2306] | +0,1285 [+0,1183, +0,1371] | +0,2375 [+0,2339, +0,2411] | +0,1909 [+0,1879, +0,1941] |
| `machado` | +0,2295 [+0,2259, +0,2329] | +0,2204 [+0,2133, +0,2290] | +0,2315 [+0,2275, +0,2354] | +0,1286 [+0,1181, +0,1374] | +0,2416 [+0,2380, +0,2452] | +0,1927 [+0,1896, +0,1958] |

### 5. Bootstrap pareado frente a `glm4-moe-32e`

Cuando tomamos `glm4-moe-32e` como referencia, vemos que `lorca`, `lorca-suave` y `cauce-moe16` le ganan en 3-gramas repetidos pero quedan por debajo en `FLORES-200` con todo el intervalo de confianza del 95 % negativo:

| Modelo | Δ ponderado [IC95] | Δ boletines | Δ wiki | Δ rep3 | Δ nov3 | Δ FLORES |
|---|---|---|---|---|---|---|
| `baseline` | -0,1449 [-0,1471, -0,1427] | -0,1447 [-0,1497, -0,1400] | -0,1450 [-0,1474, -0,1426] | -0,0647 [-0,0709, -0,0577] | -0,1546 [-0,1570, -0,1522] | -0,1309 [-0,1335, -0,1283] |
| `normuon-v4` | -0,0592 [-0,0608, -0,0575] | -0,0568 [-0,0595, -0,0546] | -0,0597 [-0,0615, -0,0578] | -0,0199 [-0,0240, -0,0156] | -0,0639 [-0,0655, -0,0622] | -0,0569 [-0,0590, -0,0548] |
| `qwen3-muon-5080` | -0,0717 [-0,0732, -0,0700] | -0,0666 [-0,0694, -0,0640] | -0,0726 [-0,0743, -0,0707] | -0,0161 [-0,0195, -0,0122] | -0,0784 [-0,0801, -0,0765] | -0,0638 [-0,0658, -0,0617] |
| `loop-70m-pure` | -0,0594 [-0,0611, -0,0576] | -0,0523 [-0,0558, -0,0486] | -0,0606 [-0,0625, -0,0587] | +0,0067 [+0,0037, +0,0099] | -0,0674 [-0,0693, -0,0653] | -0,0583 [-0,0604, -0,0561] |
| `loop-74m-copy` | -0,0345 [-0,0365, -0,0325] | -0,0328 [-0,0363, -0,0292] | -0,0346 [-0,0368, -0,0323] | +0,0384 [+0,0348, +0,0420] | -0,0433 [-0,0453, -0,0412] | -0,0502 [-0,0524, -0,0481] |
| `lorca` | +0,0003 [-0,0013, +0,0018] | +0,0010 [-0,0016, +0,0040] | +0,0003 [-0,0015, +0,0021] | +0,0468 [+0,0424, +0,0509] | -0,0053 [-0,0068, -0,0039] | -0,0116 [-0,0135, -0,0097] |
| `lorca-suave` | +0,0035 [+0,0020, +0,0051] | +0,0036 [+0,0012, +0,0065] | +0,0037 [+0,0020, +0,0055] | +0,0463 [+0,0421, +0,0502] | -0,0017 [-0,0033, +0,0001] | -0,0075 [-0,0093, -0,0056] |
| `cauce-moe16` | +0,0108 [+0,0094, +0,0123] | +0,0109 [+0,0086, +0,0136] | +0,0109 [+0,0092, +0,0126] | +0,0468 [+0,0425, +0,0507] | +0,0065 [+0,0051, +0,0080] | -0,0079 [-0,0098, -0,0061] |
| `engram-moe-20m` | +0,0808 [+0,0790, +0,0826] | +0,0760 [+0,0725, +0,0807] | +0,0820 [+0,0800, +0,0839] | +0,0637 [+0,0593, +0,0679] | +0,0829 [+0,0811, +0,0846] | +0,0601 [+0,0581, +0,0621] |
| `machado` | +0,0845 [+0,0825, +0,0865] | +0,0758 [+0,0726, +0,0800] | +0,0865 [+0,0842, +0,0887] | +0,0639 [+0,0592, +0,0683] | +0,0870 [+0,0850, +0,0889] | +0,0618 [+0,0599, +0,0638] |

## Límites y seguridad

Hay que tener en cuenta que estas métricas son diagnósticas y no sustituyen el protocolo oficial de evaluación ni modifican `LEADERBOARD.md`. Por seguridad, la CLI bloquea la carga de cualquier checkpoint con `auto_map` si no se indica `--codigo-revisado`, y rechaza referencias externas sin una revisión hexadecimal de 40 caracteres fijada de antemano.
