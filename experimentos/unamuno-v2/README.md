# unamuno-v2: alberti-v4 con hiperconexiones mHC de 4 streams

unamuno-v2 junta dos trabajos ajenos de Parámetro golfo y los prepara para entrenarse en una sola RTX 5090 de 32 GB. La base es **alberti-v4**, de [@Iznardo](https://github.com/Iznardo) ([PR #193](https://github.com/cervanteslabs/parametro-golfo/pull/193), 0,9534 de BPB ponderado). A esa base le añadimos las **hiperconexiones con restricción de variedad (mHC) de 4 streams** que [@DAG00DAG33](https://github.com/DAG00DAG33) midió en [PR #190](https://github.com/cervanteslabs/parametro-golfo/pull/190): sobre su propio MoE-16 bajaron el BPB de 0,9916 a 0,9865 cambiando solo esa pieza.

Aquí no hay resultados todavía. Esta carpeta contiene el código, los tests y los scripts para medir y entrenar, y la pregunta sigue abierta: ¿se mantiene la mejora de mHC sobre un modelo mucho más elaborado que el de #190?

## De dónde sale cada fichero

| Fichero | Origen | Cambios |
|---|---|---|
| `modeling_w7.py` | alberti-v4, [Iznardo/parametro-golfo@f2c477a](https://github.com/Iznardo/parametro-golfo/commit/f2c477a5346bbe77d010d7d870e1c80c0052278c) | `mhc_streams`, `MHCSublayer`, `sinkhorn_knopp` (de #190) y el bucle del tronco con varios streams |
| `optim_w7.py` | alberti-v4 | los parámetros de mHC van a AdamW sin weight decay |
| `flops_audit_w7.py` | alberti-v4 | coste elemento a elemento de mHC y medida sobre una copia equivalente en FLOPs |
| `train_w7.py` | alberti-v4 | flag `--mhc-streams` |
| `tests/referencia_alberti_v4/` | alberti-v4, sin tocar | copia de referencia para comparar bit a bit |
| `tests/`, `vast/` | nuevos | |

El código de Iznardo y el de DAG00DAG33 se publican bajo Apache-2.0, igual que este. Cada fichero modificado lo indica en su cabecera. El `modal_w7.py` original no se copia porque solo sirve para su proveedor de GPU, y en su lugar están los scripts de `vast/`.

Con `--mhc-streams 1`, que es el valor por defecto, el modelo es alberti-v4 sin cambios. El test `test_mhc1_bit_identical_to_alberti_v4` lo comprueba con los mismos pesos, logits, pérdida, gradientes y dos pasos del optimizador idénticos bit a bit frente a la copia original.

## Qué es mHC

En un Transformer normal cada capa suma su salida a un único vector por token, el residuo. Con mHC ese residuo se convierte en `n = 4` copias, los streams, que evolucionan por separado. Alrededor de cada subcapa (atención o MoE) hay tres juegos de coeficientes que dependen del token:

- `H_pre`, una softmax sobre los 4 streams que decide qué mezcla de ellos entra en la subcapa;
- `H_post = 2·sigmoid(...)`, que decide cuánto de la salida se escribe en cada stream;
- `H_res`, una matriz 4×4 que mezcla los streams entre sí. Para que sea doblemente estocástica se proyecta con 6 iteraciones de Sinkhorn-Knopp.

La subcapa sigue trabajando con anchura 512, así que los FLOPs de atención y MoE no cambian. Lo que se añade son las proyecciones que producen esos coeficientes (`4·512 → 24` por subcapa) y el trabajo de leer, escribir y mezclar los streams.

Al empezar, las proyecciones valen cero, `H_res` es casi la identidad y los 4 streams son copias del embedding. El modelo arranca entonces como un residuo normal, igual que alberti-v4, que arranca con sus saltos U-Net y su mezcla `x0` a cero.

## Cómo encaja mHC en alberti-v4

#190 sustituyó los saltos U-Net y los escalares `x0` de su modelo por mHC, y la mejora que publicó corresponde a ese cambio. Nosotros hacemos lo mismo. Con mHC desaparecen los saltos U-Net por canal (`unet_scales`) y la mezcla del embedding en cada capa (`layer.mix · start`), y todo lo demás de alberti-v4 se conserva.

alberti-v4 escribe en el residuo desde fuera de los bloques en varios sitios: el PLE de todas las capas, la inyección léxica y la ROSA canónica de la capa 9, los Engram de las capas 5 y 12 y las lecturas de las capas 5, 8 y 12 para ReadoutSkip y backout. Cada uno de esos sitios **lee la media de los 4 streams y suma su incremento a los 4 por igual**. Como las columnas de `H_res` suman exactamente 1, mezclar los streams no cambia su media. Así, la media sigue desempeñando el papel del residuo de alberti-v4, y con `n = 1` estas operaciones coinciden con las originales. Tras la última capa el modelo vuelve a un solo vector con esa media, y desde ahí la cabeza de 11 ramas, el puntero, los sufijos y CausalDeltaReadout funcionan como en alberti-v4.

Las Value Embeddings y el ValueResidual `v0` están dentro de la atención, así que no se tocan. Las convoluciones Canon-A y Canon-C se aplican a lo que entra en cada subcapa, como antes.

Además, hay tres decisiones pequeñas que conviene conocer:

1. **La mezcla de streams va en FP32 y fuera de autocast.** Si `H_res @ X` se calculara en BF16, el residuo se redondearía a BF16 en cada una de las 36 subcapas. El residuo de alberti-v4 ya iba en FP32, y aquí se mantiene así.
2. **Una sola proyección.** #190 usa tres capas lineales para los coeficientes, y aquí se funden en una de `2048 → 24`. Las cuentas son las mismas y se ahorran dos lanzamientos de GEMM por subcapa.
3. **Optimizador.** Los parámetros de mHC van a AdamW sin weight decay, nunca a NorMuon ni a AdEMAMix. La proyección usa el ritmo de aprendizaje de las puertas (`lr_head`) y los sesgos y `alpha` el de los escalares. #190 aplicaba un weight decay de 0,01 a estas matrices, pero aquí lo evitamos porque empujaría a `H_res` lejos de la identidad inicial.

Hay dos detalles que vienen de #190 y no cambiamos:

- Con 6 iteraciones de Sinkhorn, las columnas de `H_res` suman 1 exactamente y las filas solo aproximadamente. Las matrices casi diagonales convergen despacio, y en el test, con la identidad más una perturbación pequeña, las filas se desvían casi un 4 %. Para conservar la media basta con las columnas, pero la cota de norma espectral ≤ 1 que motiva Sinkhorn solo se cumple de forma aproximada. Se pueden subir las iteraciones con `mhc_sinkhorn_iters`, aunque entonces la receta ya no es la de #190.
- Hay cuatro parámetros sin efecto. En la capa 0 los 4 streams son copias idénticas, así que `H_pre` da igual. Y como la cabeza lee la media de los streams, la `H_res` de la última subcapa no la cambia. Les llega un gradiente que es solo ruido numérico y no influyen en la salida.

## Presupuesto

Todas las cifras de esta tabla salen de `tests/test_unamuno_v2.py::test_full_run_flops_within_cap`, que replica la auditoría de alberti-v4 a escala real.

| | alberti-v4 | unamuno-v2 (+mHC) |
|---|---:|---:|
| Parámetros totales | 713.660.886 | 715.417.506 |
| Parámetros activos | 64.600.406 | 66.357.026 |
| Pasos × batch | 11.953 × 64 | 11.636 × 64 |
| Tokens | 764.992.000 | 744.704.000 |
| Filas distintas / repetidas | 500.000 / 264.992 | 500.000 / 244.704 |
| Épocas | 1,53 | 1,49 |
| 6·N·D con activos | 2,9651 × 10¹⁷ | 2,9650 × 10¹⁷ |
| Contabilidad extendida (FlopCounterMode y extras) | 2,9274 × 10¹⁷ | 2,9673 × 10¹⁷ |
| **FLOPs declarados (el máximo de los dos)** | **2,9651 × 10¹⁷** | **2,9673 × 10¹⁷** |
| Margen hasta 3 × 10¹⁷ | 1,16 % | 1,09 % |

mHC añade 1.756.620 parámetros activos (1.770.444 de mHC menos los 13.824 de U-Net y `mix`). Para no pasarnos del presupuesto, el brazo con mHC lee 2,6 % menos tokens y mantiene el mismo 6ND que alberti-v4, como hizo #190. En este brazo manda la contabilidad extendida, porque recoge también la mezcla de streams en FP32 y 2,5 × 10¹⁵ FLOPs elemento a elemento de mHC: la normalización RMS sobre 4·512, la softmax, la sigmoide, Sinkhorn y la lectura y escritura de los streams.

La contabilidad extendida de alberti-v4 da 2,9274 × 10¹⁷ con `micro = 8`. La PR #193 declara 2,9240 × 10¹⁷ con `micro = 32`. La diferencia sale del coste fijo de componer MorphEmbed, que se paga una vez por micro-lote (4,83 GFLOPs). El test exige que nuestra cifra no se separe más de un 0,5 % de la publicada.

En un portátil no se puede medir FlopCounterMode sobre el modelo real, que en FP32 pide más de 5 GB de RAM por fila de 1.000 tokens incluso con solo 4 expertos, y la auditoría mide dos filas. Por eso el test mide una copia con 4 expertos en vez de 64 y tablas hash pequeñas, en BF16. El bucle de expertos cuesta lo mismo para cualquier número de expertos (cada token pasa por 3), y las búsquedas en tablas no cuentan como FLOPs. Lo único que cambia es el router, y su diferencia, `6·L·D·ΔE` por token, se suma de forma exacta. `test_router_fix_matches_counted_router` comprueba esa corrección en un modelo diminuto. Los recuentos de parámetros y los FLOPs del optimizador salen del modelo real instanciado en el dispositivo `meta`. Además, en la GPU `train_w7.py` repite la auditoría completa con el modelo real antes del primer paso y se detiene si supera 3 × 10¹⁷.

La ablación usa 604 y 588 pasos (38.656 y 37.632 filas, sin repetir ninguna), que equivalen a 1,498 × 10¹⁶ y 1,499 × 10¹⁶ FLOPs, un 5,0 % del presupuesto en cada brazo.

## Memoria y velocidad en una RTX 5090

**No lo hemos medido**, porque el portátil donde se preparó no tiene GPU CUDA. `vast/medir.sh` mide la VRAM pico y los tok/s de los dos brazos con micro-lotes de 16, 8 y 4, y proyecta las horas del run completo.

La parte fija se calcula a partir de los tamaños de los tensores: 12,8 GB entre pesos FP32, gradientes, EMA y los estados de NorMuon, AdamW y AdEMAMix, y es casi igual en los dos brazos. Las activaciones solo se pueden estimar. alberti-v4 marcó 65,4 GB en la B200 con `micro = 32`, lo que da unos 1,6 GB por fila. Según ese cálculo, `micro = 8` rondaría los 26 GB sin mHC. Con mHC, los 4 streams FP32 que se guardan en cada subcapa añadirían unos 0,5 GB por fila, hasta unos 30 GB. Eso cabe muy justo, así que si falla hay que usar `micro = 4`. El batch efectivo sigue siendo 64 con cualquier micro-lote. Cambian los redondeos y las máscaras de dropout, no la receta.

Las velocidades son una extrapolación aún más débil. alberti-v4 hizo 212.8k tok/s en la B200, y en #190 mHC sin kernel fusionado bajó la velocidad un 36 % (de 136.6k a 86.8k tok/s). Unamuno v1, un modelo distinto y más pequeño, hizo 96k tok/s en una RTX 5090. Hasta que `medir.sh` dé cifras, estas horas no sirven para presupuestar.

## Reproducir

En CPU, desde la raíz del repositorio (torch 2.11 y transformers 4.57.6 bastan):

```bash
python -m pytest -q -m "not slow" experimentos/unamuno-v2/tests   # 6 tests, segundos
python -m pytest -q -m slow experimentos/unamuno-v2/tests         # auditoría de FLOPs, ~5 min y ~5 GB de RAM
```

En la 5090, con el repositorio copiado en `$W/pg` (por defecto `W=/workspace/unamuno-v2`):

```bash
bash pg/experimentos/unamuno-v2/vast/setup.sh        # venv con torch cu130 y tokenizador oficial
bash pg/experimentos/unamuno-v2/vast/medir.sh        # puerta de GPU, tests, VRAM y tok/s por brazo y micro-lote
setsid nohup bash pg/experimentos/unamuno-v2/vast/ablacion.sh > runs/ablacion.log 2>&1 &
bash pg/experimentos/unamuno-v2/vast/run_full.sh mhc # o alberti; MICRO_OVERRIDE=4 si 8 no cabe
```

`ablacion.sh` entrena los dos brazos con la misma semilla y evalúa con el examen oficial el `ck_100_raw` y el `ck_100` de cada uno. La comparación principal es la de `ck_100_raw`, porque en 600 pasos la EMA de alberti-v4 (`alpha = max(1/paso, 0,002)`) es casi la media de todo el run. `run_full.sh` guarda `ck_010` … `ck_100` y `ck_100_raw` (sin EMA). Si el entrenamiento se cae, lo reanuda desde el último estado guardado, que se escribe cada 10 minutos, y al terminar evalúa los cinco cortes con `evaluar_ejecucion.py`. El estado se puede consultar en `runs/full_<brazo>/ESTADO`.

La receta es la de alberti-v4 en #193: preset `alberti_v4_b`, `--ademamix`, `--ema-rate 0.0020`, semilla 101, batch 64 y las primeras 500.000 filas del shard 0 en orden. El examen se evalúa con `batch_size 2`, porque la evaluación FP32 de alberti-v4 materializa los pesos de los tres expertos de cada token (unos 4 GB en FP32 por cada 1.000 tokens, entre subida y bajada) y con lotes más grandes no cabe en 32 GB.

## Riesgos

- **La señal a 5 %.** En #190 la ventaja de mHC era de −3,8 mBPB en `ck_010` solo −0,5 en `ck_025` y fue creciendo durante la segunda época hasta −5,1. Una ablación a 5 % del presupuesto puede no distinguir los brazos.
- **La velocidad.** Sin un kernel fusionado, mHC puede alargar mucho el run por el ancho de banda de memoria, como ya ocurrió en #190.
- **`F.grouped_mm` en sm_120.** `vast/check_gpu.py` compara el camino rápido (BF16, grouped_mm) con el camino FP32 por experto antes de gastar nada.
- **Compilación.** `torch.compile` de todo el objetivo ahora también desenrolla 36 bucles de Sinkhorn. Si tarda demasiado, `--no-compile` sirve de alternativa.
