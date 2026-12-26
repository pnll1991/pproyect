# Resultados por tarea y variante

Mediana por trayectoria en tres repeticiones, salvo el control original de una repetición. El tiempo total incluye preparación y recuperación. Los aciertos cuentan turnos exactos sobre todos los intentos. Las columnas de entradas y trabajo usan tokens. VRAM corresponde al proceso del motor. El TTFT corresponde a la mediana por turno del tiempo hasta el primer token de la respuesta, incluyendo el costo anterior de solicitar una recuperación. Las tasas de decodificación excluyen el primer token de cada solicitud. Ver [método y variantes](../../rtx3090/README.md).

## edit-ts

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/3 | 549,7 | 95,2 | 94,1 | 821,3 | 434 | 0 | 434 | 592 | 374 | 17.940 |
| bridge | 3/3 | 559,1 | 95,3 | 94,2 | 804,7 | 434 | 0 | 434 | 608 | 374 | 17.940 |
| all | 3/3 | 563,9 | 94,4 | 93,4 | 794,9 | 434 | 0 | 434 | 608 | 374 | 17.940 |
| production | 1/1 | 528,4 | 90,2 | 88,6 | 852,5 | 434 | 0 | 434 | — | 374 | 17.938 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 3/3 · production ↔ base 3/3 · production ↔ bridge 3/3.

## edit-rs

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/3 | 883,0 | 100,1 | 99,2 | 548,2 | 491 | 0 | 491 | 1.040 | 430 | 17.940 |
| bridge | 3/3 | 639,1 | 101,9 | 100,7 | 802,4 | 491 | 0 | 491 | 680 | 430 | 17.940 |
| all | 3/3 | 626,1 | 101,7 | 100,7 | 818,4 | 491 | 0 | 491 | 680 | 430 | 17.940 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 3/3.

## edit-many

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/3 | 1.272,6 | 98,3 | 97,3 | 322,0 | 450 | 0 | 450 | 1.448 | 379 | 17.940 |
| bridge | 3/3 | 1.212,5 | 97,7 | 96,7 | 338,5 | 450 | 0 | 450 | 1.384 | 379 | 17.940 |
| all | 3/3 | 1.196,5 | 98,8 | 97,7 | 344,6 | 450 | 0 | 450 | 1.384 | 379 | 17.940 |
| production | 1/1 | 1.202,0 | 92,6 | 91,0 | 340,9 | 450 | 0 | 450 | — | 379 | 17.938 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 3/3 · production ↔ base 3/3 · production ↔ bridge 3/3.

## negative

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/3 | 132,2 | 42,5 | 42,0 | 613,0 | 54 | 0 | 54 | 64 | 56 | 17.940 |
| bridge | 3/3 | 133,8 | 44,2 | 43,7 | 614,9 | 54 | 0 | 54 | 64 | 56 | 17.940 |
| all | 3/3 | 134,9 | 43,1 | 42,6 | 604,8 | 54 | 0 | 54 | 64 | 56 | 17.940 |
| production | 1/1 | 129,7 | 42,0 | 41,4 | 628,7 | 54 | 0 | 54 | — | 56 | 17.938 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 3/3 · production ↔ base 3/3 · production ↔ bridge 3/3.

## prefix

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 33/33 | 6.842,6 | 442,8 | 5.806,2 | 163,3 | 226.658 | 188.416 | 38.242 | 424 | 99 | 17.940 |
| transparent | 33/33 | 13.504,4 | 650,1 | 12.481,3 | 166,1 | 155.425 | 71.680 | 83.745 | 416 | 99 | 17.940 |
| stable | 33/33 | 6.868,1 | 450,3 | 5.825,8 | 162,6 | 226.658 | 188.416 | 38.242 | 424 | 99 | 17.940 |
| bridge | 33/33 | 6.937,0 | 452,7 | 5.838,6 | 147,7 | 226.658 | 188.416 | 38.242 | 496 | 99 | 17.940 |
| immediate | 33/33 | 15.216,4 | 679,4 | 14.219,4 | 166,5 | 155.891 | 61.440 | 94.451 | 416 | 99 | 17.940 |
| batched | 33/33 | 10.622,1 | 475,8 | 9.593,4 | 164,7 | 181.617 | 118.784 | 62.833 | 416 | 99 | 17.940 |
| both | 33/33 | 10.647,4 | 503,3 | 9.612,0 | 162,2 | 181.803 | 118.784 | 63.019 | 424 | 99 | 17.940 |
| all | 33/33 | 10.861,6 | 533,0 | 9.755,7 | 146,8 | 181.803 | 118.784 | 63.019 | 496 | 99 | 17.940 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 33/33 · both ↔ all 33/33.

## recall1

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/3 | 2.274,0 | 2.233,8 | 2.193,7 | 202,3 | 14.748 | 0 | 14.748 | 24 | 9 | 17.940 |
| transparent | 3/3 | 2.900,5 | 2.886,1 | 2.538,6 | 191,2 | 27.246 | 10.240 | 17.006 | 248 | 55 | 17.940 |
| stable | 3/3 | 2.261,2 | 2.220,9 | 2.179,9 | 201,3 | 14.748 | 0 | 14.748 | 24 | 9 | 17.940 |
| bridge | 3/3 | 2.292,4 | 2.258,9 | 2.218,8 | 235,2 | 14.748 | 0 | 14.748 | 24 | 9 | 17.940 |
| both | 3/3 | 2.840,4 | 2.826,2 | 2.449,7 | 185,2 | 28.557 | 12.288 | 16.269 | 248 | 55 | 17.940 |
| all | 3/3 | 2.814,9 | 2.794,1 | 2.426,1 | 178,1 | 28.557 | 12.288 | 16.269 | 272 | 55 | 17.940 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 3/3 · both ↔ all 6/6.

## recall3

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 9/9 | 3.325,8 | 556,1 | 2.989,0 | 114,9 | 48.558 | 28.672 | 19.886 | 200 | 27 | 17.940 |
| transparent | 9/9 | 4.365,7 | 1.556,5 | 3.736,3 | 154,9 | 55.051 | 30.720 | 24.331 | 376 | 75 | 17.940 |
| stable | 9/9 | 3.374,3 | 569,4 | 3.037,5 | 114,1 | 48.558 | 28.672 | 19.886 | 200 | 27 | 17.940 |
| bridge | 9/9 | 3.428,8 | 562,2 | 3.065,1 | 106,8 | 48.558 | 28.672 | 19.886 | 216 | 27 | 17.940 |
| both | 9/9 | 3.645,1 | 986,9 | 3.051,4 | 165,8 | 62.967 | 43.008 | 19.959 | 368 | 75 | 17.940 |
| all | 9/9 | 3.578,5 | 920,1 | 3.029,0 | 187,2 | 62.967 | 43.008 | 19.959 | 312 | 75 | 17.940 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 9/9 · both ↔ all 12/12.

## absent

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 6/9 | 3.321,7 | 550,2 | 2.955,9 | 183,5 | 48.559 | 28.672 | 19.887 | 232 | 47 | 17.940 |
| transparent | 6/9 | 3.481,9 | 590,6 | 3.107,5 | 183,1 | 41.112 | 20.480 | 20.632 | 232 | 47 | 17.940 |
| stable | 6/9 | 3.332,5 | 554,3 | 2.963,9 | 182,5 | 48.559 | 28.672 | 19.887 | 232 | 47 | 17.940 |
| bridge | 6/9 | 3.355,3 | 553,5 | 2.946,9 | 157,5 | 48.559 | 28.672 | 19.887 | 272 | 47 | 17.940 |
| both | 6/9 | 3.137,8 | 467,1 | 2.748,3 | 166,6 | 45.061 | 26.624 | 18.437 | 248 | 47 | 17.940 |
| all | 6/9 | 3.170,5 | 467,6 | 2.757,4 | 158,0 | 45.061 | 26.624 | 18.437 | 264 | 47 | 17.940 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 9/9 · both ↔ all 9/9.

## mixed

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 18/18 | 5.747,0 | 469,9 | 4.012,9 | 281,3 | 102.113 | 75.776 | 26.337 | 1.592 | 424 | 17.940 |
| transparent | 15/18 | 5.372,0 | 614,9 | 4.823,7 | 253,0 | 83.185 | 51.200 | 31.985 | 208 | 73 | 17.940 |
| stable | 18/18 | 5.817,9 | 483,0 | 4.006,0 | 281,5 | 102.113 | 75.776 | 26.337 | 1.592 | 424 | 17.940 |
| bridge | 18/18 | 5.891,4 | 480,7 | 4.101,9 | 276,6 | 102.113 | 75.776 | 26.337 | 1.592 | 424 | 17.940 |
| both | 15/18 | 6.383,2 | 532,0 | 5.845,4 | 240,7 | 96.266 | 57.344 | 38.922 | 216 | 73 | 17.940 |
| all | 15/18 | 6.412,6 | 540,8 | 5.864,2 | 231,6 | 96.266 | 57.344 | 38.922 | 240 | 73 | 17.940 |

Paridad exacta de IDs y fin en solicitudes con la misma historia de entrada. base ↔ bridge 18/18 · both ↔ all 18/18.

## probe4095

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/9 | 2.404,1 | 605,6 | 2.203,3 | 120,1 | 25.127 | 10.240 | 14.887 | 40 | 13 | 17.940 |

## probe4096

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/9 | 3.847,7 | 1.594,8 | 3.697,3 | 142,0 | 25.128 | 0 | 25.128 | 40 | 13 | 17.940 |

## probe4097

| Variante | Aciertos | Total ms | TTFT ms | Prefill ms | tok/s dec. | Entrada | Caché | Evaluados | Verificados | Salida | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 3/9 | 3.862,1 | 1.603,5 | 3.710,6 | 145,9 | 25.129 | 0 | 25.129 | 40 | 13 | 17.940 |

## Copia y validación del objetivo

Cada celda muestra la mediana de los contadores acumulados de una trayectoria. Un puente útil debe aceptar primero el tramo neuronal y luego al menos un token de la copia. Los parciales cuentan como útiles. Los intentos incluyen búsquedas sin coincidencia. La copia ordinaria y la neuronal son contadores independientes.

| Tarea | Variante | DFlash aceptados | Copia ordinaria aceptada | Intentos | Aciertos | Útiles | Rechazo sin copia | Parciales | Copia aceptada | Después de siete |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edit-ts | base | 13 | 351 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| edit-ts | bridge | 13 | 319 | 2 | 2 | 2 | 0 | 0 | 33 | 32 |
| edit-ts | all | 13 | 319 | 2 | 2 | 2 | 0 | 0 | 33 | 32 |
| edit-rs | base | 14 | 402 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| edit-rs | bridge | 14 | 359 | 2 | 2 | 2 | 0 | 0 | 48 | 48 |
| edit-rs | all | 14 | 359 | 2 | 2 | 2 | 0 | 0 | 48 | 48 |
| edit-many | base | 48 | 302 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| edit-many | bridge | 48 | 235 | 7 | 7 | 7 | 0 | 5 | 74 | 73 |
| edit-many | all | 48 | 235 | 7 | 7 | 7 | 0 | 5 | 74 | 73 |
| negative | base | 47 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| negative | bridge | 47 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| negative | all | 47 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| prefix | base | 61 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| prefix | bridge | 53 | 12 | 11 | 9 | 0 | 9 | 0 | 0 | 0 |
| prefix | all | 54 | 11 | 11 | 10 | 1 | 9 | 1 | 1 | 0 |
| recall1 | base | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recall1 | bridge | 5 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 0 |
| recall1 | all | 19 | 18 | 8 | 2 | 1 | 1 | 0 | 5 | 3 |
| recall3 | base | 16 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recall3 | bridge | 14 | 3 | 4 | 2 | 0 | 2 | 0 | 0 | 0 |
| recall3 | all | 29 | 9 | 11 | 4 | 2 | 2 | 0 | 17 | 11 |
| absent | base | 14 | 23 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| absent | bridge | 16 | 16 | 4 | 3 | 1 | 2 | 0 | 5 | 3 |
| absent | all | 11 | 23 | 5 | 2 | 0 | 2 | 0 | 0 | 0 |
| mixed | base | 78 | 307 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mixed | bridge | 74 | 240 | 12 | 11 | 7 | 4 | 5 | 73 | 73 |
| mixed | all | 24 | 32 | 5 | 4 | 1 | 3 | 1 | 1 | 0 |

## Resumen de Pi frente a la conservación literal

El prefijo exacto exige comenzar por `LARCH/VIOLET/`. La columna de recuperación indica cuántas veces el modelo pidió el primer resultado correcto. La integridad se comprueba después y cuenta todos los resultados recuperados literalmente con su fuente. El tiempo completo incluye resúmenes, consultas y recuperaciones solicitadas. Referencias y aciertos se suman entre repeticiones.

| Ciclos | Variante | Respuesta exacta | Prefijo exacto | Prosa literal | Recuperación | Integridad | Total ms | Compactar ms | Evaluados | Salida |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | full | 3/3 | 3/3 | 3/3 | — | — | 242,9 | — | 1.303 | 12 |
| 1 | pi-summary | 0/3 | 0/3 | 0/3 | — | — | 1.410,9 | 1.021,8 | 1.348 | 332 |
| 1 | tc | 0/3 | 0/3 | 3/3 | 0/3 | 3/3 | 160,3 | 0,3 | 426 | 18 |
| 3 | full | 3/3 | 3/3 | 3/3 | — | — | 600,9 | — | 3.683 | 12 |
| 3 | pi-summary | 0/3 | 0/3 | 0/3 | — | — | 4.080,3 | 3.594,4 | 4.229 | 1.186 |
| 3 | tc | 0/3 | 1/3 | 3/3 | 3/3 | 9/9 | 718,8 | 0,7 | 2.514 | 63 |
