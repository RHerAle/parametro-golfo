## Qué hace y por qué

Unamuno es un modelo causal para minigolfo que separa capacidad de cómputo. Tiene 453 M de parámetros, pero en las operaciones matriciales cada token pasa por unos 19 M; el resto son tablas que se leen por índice y expertos que ese token no activa.

La apuesta parte de que el reglamento limita los FLOPs y no el total de parámetros. Con un modelo activo tan pequeño, una pasada por las 500 000 filas permitidas deja la mayor parte del presupuesto sin usar, así que entrenamos cuatro vueltas y las declaramos. Es un experimento sobre cuánto rinde repetir datos cuando hay memoria léxica grande, y el resultado interesa también si sale mal.

## Parámetros

| Componente | Parámetros |
|---|---:|
| Tablas léxicas de entrada (`lex_v6`) | 268 391 872 |
| Tablas previas a la cabeza (`post_engram`) | 33 544 448 |
| Expertos MoE no activados por un token | 127 926 272 |
| Tabla de tokens | 4 194 304 |
| Activos | 19 364 401 |
| **Total** | **453 421 297** |

Entre los activos contamos 4 194 304 parámetros de cabeza, 3 166 366 de atención, 4 272 128 del MoE compartido, 262 144 de router y 6 328 320 de expertos enrutados. Los 1 141 139 restantes son proyecciones léxicas, convoluciones, escalares y la cabeza de recuperación. Contando además la tabla de tokens y una fila activa por tabla, los activos suben a 23 559 985.

## Arquitectura

### Tronco

Son 16 capas de anchura 256 con atención de 4 cabezas de consulta y 2 de clave y valor, de dimensión 64. Cada capa usa RoPE, normalización RMS de consultas y claves con ganancia aprendida, una puerta por cabeza calculada con todo el estado y un coeficiente XSA aprendido por cabeza, que resta parte de la proyección de la salida sobre su propio valor.

Mezclamos los valores de la primera capa en las siguientes, lo que se conoce como ValueResidual. Antes de la atención y antes del MoE hay una convolución causal por canal de tamaño 8, inicializada como identidad. El tronco añade 8 saltos tipo U-Net por canal y una lectura ponderada de las 16 capas.

### Mezcla de expertos

Cada capa tiene un experto compartido de 512 unidades con puerta y 64 expertos de 256 unidades, de los que cada token usa 3. Los pesos de selección son sigmoides normalizadas y la activación es un spline cuadrático de 7 nudos, compartido por los expertos de la capa.

Para equilibrar la carga combinamos una pérdida auxiliar de peso 0,005 y un sesgo del router con `gamma = 0,005`, que congelamos en el último 10 % del entrenamiento. Los pesos de los expertos forman dos tensores tridimensionales contiguos, que en GPU con BF16 se evalúan con `F.grouped_mm`.

### Memoria léxica

Las tablas derivadas del `tokenizer.json` oficial decodifican los bytes como UTF-8 antes de normalizar mayúsculas, de modo que `ción` y `CIÓN` comparten identificador canónico. Los prefijos y sufijos conservan la frontera de palabra, lo que separa un sufijo interno de una palabra que empieza igual.

La primera etapa son 10 tablas de menos de 262 144 entradas, indexadas por n-gramas crudos y canónicos, afijos y la concordancia entre la palabra anterior y la actual. Ese último índice apunta a lenguas como el euskera, donde una palabra suele ocupar varios tokens. La memoria entra en los embeddings y se reinyecta en las capas 1 a 15 con proyecciones de rango 64.

La segunda etapa son 8 tablas de menos de 131 072 entradas de dimensión 32, situadas justo antes de la cabeza. Una puerta por producto escalar decide cuánto aportan según el contexto.

### Cabeza de salida

La salida es una mezcla de 12 distribuciones que un router pondera en cada posición. Son el generador habitual, tres punteros de copia, de los que uno cruza la última capa con una intermedia, un puntero de inducción y siete estimadores de sufijos.

Los estimadores de sufijos cubren órdenes de 1 a 8, un patrón con salto y una versión sobre identificadores canónicos, con descuentos aprendidos al estilo Kneser-Ney en los órdenes bajos. Además, dos lecturas de tipo ROSA buscan la repetición más larga del contexto e inyectan su continuación en los embeddings y en la capa 8.

Ninguna de estas rutas cruza un `<eos>`, y los punteros y sufijos no copian `<eos>`. Los tests comprueban la causalidad por prefijo y que un documento no influye en el siguiente.

## Datos y presupuesto

Los datos son `rubenfb23/parametro-golfo-train` en la revisión `afaac338583a34e7437504a26f2bfb12f7424285`, sin barajar. Se leen las primeras 500 000 filas distintas cuatro veces: 2 000 000 de filas, 2000 M de tokens y 12 500 pasos de 160 secuencias de 1000 tokens. Las filas repetidas declaradas son 1 500 000.

Una sola vuelta costaría cerca de la cuarta parte del presupuesto. Repetir permite gastarlo sin agrandar el modelo activo. Los cortes `ck_010` y `ck_025` caen dentro de la primera vuelta; `ck_050`, `ck_075` y `ck_100` cierran la segunda, la tercera y la cuarta.

| Convención | FLOPs |
|---|---:|
| 6ND con los activos | 2,324 × 10¹⁷ |
| 6ND contando la tabla de tokens | 2,827 × 10¹⁷ |
| Contabilidad extendida, la declarada | 2,903 × 10¹⁷ |

La contabilidad extendida deja un margen del 3,24 % bajo el tope. `flops_unamuno.py` mide con `FlopCounterMode` la ida y vuelta de una fila, descuenta el triángulo no causal de la atención y suma convoluciones, NorMuon, EMA, índices de tablas y una reserva para ROSA.

No cuenta las consultas a tablas como producto de matrices. Tampoco cuenta las operaciones elemento a elemento, las máscaras enteras o booleanas de tamaño T × T de la cabeza ni la actualización de AdamW.

## Entrenamiento

Actualizamos con NorMuon las matrices del tronco y de los expertos, con 5 y 3 iteraciones de Newton-Schulz respectivamente, y con AdamW todo lo demás. El learning rate calienta 5 pasos, se mantiene y decae con forma de raíz cuadrada en el 40 % final, hasta el 0,5 % del máximo. Los pesos evaluados son la media móvil exponencial con tasa 0,002.

La pérdida de cada fila se normaliza por sus bytes, como la métrica, y los objetivos `<eos>` pesan 0,10. Una ponderación en dos fases sube gradualmente el peso de las lenguas cooficiales y de Wikipedia sin cambiar el orden de lectura.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_unamuno.py \
  --ablation-arm unamuno --micro 20 --ema-on-gpu --compile --batch 160 \
  --max-rows 2000000 --save-every 500 --log-every 50 \
  --cache-dir <datos> --tokenizer <tokenizer.json> --out <salida>
```

La semilla es 101, el valor por defecto de `--seed`. En una NVIDIA GeForce RTX 5090 (torch 2.14.1+cu130, BF16) el paso tarda 1,59 s, a unos 96 000 tokens por segundo, con 25,34 GB de VRAM y unas 5,5 h en total.

Para los tests, desde la raíz del repositorio:

```bash
pytest -q experimentos/unamuno/tests
```

## Resultados

BPB en el examen v1.2, una sola semilla. El baseline queda en 1,1688 ponderado.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` | 200 M | 1,0231 | 1,1333 | 1,1905 | 1,2919 | 1,1324 |
| `ck_025` | 500 M | 0,9335 | 1,0265 | 1,0830 | 1,1715 | 1,0296 |
| `ck_050` | 1000 M | 0,9095 | 0,9948 | 1,0554 | 1,1418 | 1,0022 |
| `ck_075` | 1500 M | 0,9076 | 0,9964 | 1,0602 | 1,1559 | 1,0055 |
| `ck_100` | 2000 M | — | — | — | — | — |

Paramos el entrenamiento en el paso 9.950 de 12.500, así que no hay `ck_100`. El `ck_075` sale peor que el `ck_050` (+3,3 mBPB), sobre todo en gallego y euskera: el modelo ya se estaba sobreajustando en la tercera vuelta, con la tasa de aprendizaje bajando desde el paso 7.500. Las tablas léxicas entrenan sin weight decay ni dropout (`wd_lex = 0`), y esa es la causa más probable; no la hemos aislado con una ablación.

## Diseño ternario

Hemos dado a las 133 matrices del núcleo, que son las de atención, FFN compartida, expertos, cabeza y proyecciones léxicas principales, una entrada múltiplo de 256, el bloque que pide TQ2_0 en llama.cpp. Fuera del núcleo hay excepciones, como las proyecciones de subida de rango 64, y el 99,83 % de los elementos de matrices queda alineado.

Este directorio no incluye conversión a GGUF. No hemos medido la velocidad de inferencia ni la calidad cuantizada de Unamuno.

## Limitaciones

Solo tenemos una semilla, así que no sabemos qué parte de cualquier diferencia se debe al azar. Con una ejecución completa tampoco se puede atribuir el resultado a una pieza concreta de la arquitectura.

Los datos se repiten cuatro veces y 302 M de parámetros son tablas que pueden memorizar el texto de entrenamiento. El examen no se usa para entrenar, pero conviene leer la curva de los cortes repetidos con esa sospecha.

El modelo trae código propio y la evaluación necesita `trust_remote_code=True`. La cabeza compara cada posición con todas las anteriores, por lo que los parámetros activos no bastan para estimar su coste de inferencia.
