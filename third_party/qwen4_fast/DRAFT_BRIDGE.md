# DraftBridge lineal en Qwen4 IQ

Este experimento usa el motor de [engine_iq.cu](csrc/engine_iq.cu) con DFlash2 en modo `serve`. Desde la raíz del repositorio, con Bash, GCC y CUDA disponibles, ejecutá las pruebas de CPU y compilá para la RTX 3090 con memoria suficiente.

```sh
third_party/qwen4_fast/tools/build_draft_bridge.sh --test
free -h
third_party/qwen4_fast/tools/build_draft_bridge.sh
```

El script genera `build/qwen4_fast_iq_bridge` para `sm_86` e imprime su SHA-256. No inicia el motor ni reemplaza `third_party/qwen4_fast/qwen4_fast_iq`. Antes de hacer inferencia comprobá que la GPU esté libre y que no haya otro motor residente. Conservá los mismos argumentos de pesos, caché, precisión y contexto para ambas variantes.

El SHA-256 identifica el archivo usado en cada corrida. NVCC puede incluir un nombre temporal distinto en la tabla de símbolos. Para comprobar una recompilación con la misma versión de las herramientas, compará el identificador ELF con `readelf -n build/qwen4_fast_iq_bridge` o el SHA-256 de copias generadas con `strip --strip-debug -o <copia> build/qwen4_fast_iq_bridge`.

## Activación por solicitud

El puente está desactivado de origen. En un proceso aislado, `PPROYECT_DRAFT_BRIDGE=1` lo habilita para solicitudes SREQ que omitan `bridge`. Solo el valor exacto `1` lo activa. Las opciones explícitas de la solicitud tienen prioridad y se reinician al terminar cada una. El camino de muestreo con temperatura o penalizaciones y el motor sin DFlash2 omiten el puente. REQ conserva su comportamiento.

```text
SREQ 1 64 bridge=0;metrics=1;reset=1 10,20,30,40
SREQ 2 64 bridge=1;metrics=1;reset=1 10,20,30,40
SREQ 3 64 - 10,20,30,40
```

| Opción | Efecto |
|---|---|
| `bridge=0` o `bridge=1` | Desactiva o activa las búsquedas con prefijos neuronales. Mantiene la búsqueda normal. |
| `reset=1` | Invalida los puntos de control del prefijo antes de empezar y permite capturar los nuevos. Usarlo en el primer turno de cada trayectoria independiente. |
| `metrics=1` | Emite una línea `METRICS <id> <json>` antes de `END`. La línea solo lleva contadores y tiempos. Los clientes que esperan exclusivamente PRG, TOK y END deben omitir la opción. |

`metrics` y `reset` valen 0 de origen. Para volver a la base usá `bridge=0` o quitá la variable del proceso experimental y omití la opción.

## Qué se verifica

La [búsqueda lineal](csrc/draft_bridge.hpp) adapta la sección 3.3 de [DraftBridge](https://arxiv.org/pdf/2612.23924v1). Primero se intenta la copia adaptativa habitual. Si falla y quedan al menos ocho salidas, DFlash2 propone siete tokens después del ancla seleccionada por el objetivo. Cada prefijo de uno a siete tokens extiende la consulta. El índice local conserva cuatro posiciones por clave del prompt y la salida confirmada. Se comprueban los sufijos de 8, 6 y 4 tokens por igualdad exacta. El ancla pendiente y los tokens provisionales quedan fuera de la fuente de copia.

Se elige una sola continuación por longitud del sufijo, longitud del tramo neuronal compartido y capacidad. Se reutilizan grafos de 8 o 16 filas y, con coincidencias de al menos 6 tokens, hasta 32 filas. Los límites son la fuente, el contexto libre y las salidas restantes. A diferencia del artículo, aquí se conserva la prioridad de la búsqueda normal y se omiten el árbol, la mezcla de probabilidades y la decisión basada en tiempos. En UVA se separan propuesta y verificación con una sincronización adicional en los intentos del puente.

El objetivo verifica toda la cadena. Al primer desacuerdo, el motor conserva el ancla y el prefijo aceptado mediante la ruta existente de confirmación de estado, incluidas las recurrencias GDN y las convoluciones. El token correcto del objetivo se convierte en el ancla siguiente. Únicamente se indexan tokens confirmados. La prueba de CPU cubre rechazos y límites de la cadena. La paridad de estados y rendimiento requiere comparar las salidas y las reanudaciones en GPU.

## Cómo interpretar el JSON

| Campos | Unidad y criterio |
|---|---|
| `bridge_enabled`, `bridge_attempts`, `bridge_hits` | Habilitación efectiva, rondas con búsqueda neuronal y rondas donde la búsqueda cambió o extendió la propuesta. |
| `bridge_useful`, `bridge_rejected`, `bridge_partial` | Rondas con todo el tramo neuronal y al menos una copia aceptada y emitida, rechazos sin copia aceptada y rechazos después de aceptar parte de la copia. Los parciales también son útiles. Un corte por fin de secuencia o límite por sí solo no es rechazo. |
| `bridge_proposed`, `bridge_accepted`, `bridge_beyond_dflash` | Tokens de la continuación copiada propuestos, aceptados y emitidos, y subconjunto aceptado después de las siete posiciones que cubre DFlash2. |
| `dflash_rounds`, `dflash_proposed`, `dflash_accepted` | Rondas con DFlash2, incluidos los puentes. Se cuentan las posiciones neuronales enviadas al verificador y las aceptadas y emitidas. Los tokens comunes entre las propuestas son neuronales. |
| `lookup_rounds`, `lookup_proposed`, `lookup_accepted` | Rondas de copia ordinaria, posiciones verificadas de esa propuesta y tokens aceptados y emitidos. |
| `verify_tokens` | Filas evaluadas por el objetivo al decodificar, incluidas anclas, rechazos y relleno. En modo especulativo equivale a las tres cantidades propuestas más las rondas de DFlash2 y de copia ordinaria. |
| `cached`, `evaluated`, `out` | Posiciones de entrada restauradas, filas de prefill efectivamente recorridas y cantidad de IDs emitidos. Una solicitud cancelada puede recorrer solo parte de la entrada. |
| `shielded`, `saved_shield_toks` | Indican si la solicitud protegió la caché anterior y cuántas posiciones guardó para restaurarla. |
| `prefill_ms`, `decode_ms` | Tiempo del motor hasta obtener el primer token y tiempo del bucle de generación desde el segundo. El segundo excluye la construcción inicial del índice. Para la latencia total usá también un cronómetro externo. |

Las propuestas y aceptaciones excluyen el ancla inicial de cada ronda y la corrección o bonificación del objetivo. El promedio histórico `avg_accept` de END incluye el ancla.
