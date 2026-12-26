# Pi y Qwen4 en una RTX 3090

Esta prueba se ejecuta en el equipo de referencia con Node 26, Pi 1.12.0, GCC y CUDA para `sm_86`. Usa el modelo Heretic v3 GSQ IQ3_XXS local sin LoRA, PLE IQ4_NL, DFlash2 Q4, KV INT8, ventana de 122.880 tokens, máscara CJK y umbral de protección de 4096. No instala nada. Los [tamaños y rutas de los artefactos](native.mjs) corresponden a esa instalación. El adaptador revisado se comprueba por SHA-256. Si cambia su código hay que verificar primero el renderizado, el protocolo y el cierre del proceso.

## Activación temporal

Desde la raíz de pproyect, compilá una vez con memoria disponible. El ejecutable experimental se genera en `build/`. El ejecutable del servicio se conserva.

```sh
free -h
third_party/qwen4_fast/tools/build_draft_bridge.sh --test
third_party/qwen4_fast/tools/build_draft_bridge.sh
node serve/pi-isolated.mjs --check --transparent-compact --stable-history --draft-bridge
```

`--check` valida la selección del modelo de Pi y el catálogo del adaptador HTTP temporal sin cargar el modelo. Para hacer inferencia comprobá primero la disponibilidad de memoria y la ausencia de otra carga de cómputo. El lanzador vuelve a comprobar esas condiciones.

```sh
free -h
pgrep -af 'qwen4_fast|llama-server|maya-ik2'
nvidia-smi
node serve/pi-isolated.mjs --transparent-compact --stable-history --draft-bridge --prompt 'Respondé solo OK.'
```

Para varios turnos, reemplazá `--prompt '…'` por `--rpc` y usá los comandos JSON de la CLI de Pi por entrada estándar. Cada opción se puede quitar de forma independiente. Sin las tres opciones, el proceso temporal usa los comportamientos originales. Cerrar la entrada en RPC termina la sesión. El lanzador crea temporalmente un adaptador en loopback con un puerto aleatorio, credencial propia y directorio privado. Usa el código revisado del adaptador instalado con cambios acotados al binario, métricas, puerto y apagado. La CLI arranca sin sesión persistente, archivos de contexto, MCP ni herramientas incorporadas. Si se activa la recuperación, solo se habilita la herramienta local de lectura de referencias. No se modifica el servidor que usa T3.

- [Transparent Compact y recortes agrupados](../../serve/pi_context/README.md) se habilitan en Pi. Los resultados se conservan en la memoria de la rama y pierden validez al salir. El texto literal tiene límites de tamaño y tipos admitidos. El resumen estándar sigue disponible ante desborde.
- [DraftBridge](../../third_party/qwen4_fast/DRAFT_BRIDGE.md) se habilita en el motor. El lanzador pasa la variable de entorno al proceso CUDA porque el adaptador habitual usa un entorno mínimo. Para SREQ directo se puede usar `bridge=1` o `bridge=0` por solicitud.

## Reproducción

```sh
node --test --test-concurrency=1 bench/rtx3090/*.test.mjs serve/pi_context/*.test.mjs
node serve/pi_context/check-pi.mjs
node bench/rtx3090/prefix-sdk.mjs > build/prefix-sdk.jsonl
node bench/rtx3090/queue.mjs --wait-minutes 35 --dir build/medicion-nueva
node bench/rtx3090/report.mjs build/medicion-nueva/native.jsonl build/medicion-nueva/control.jsonl > build/medicion-nueva/report.json
```

El directorio para la cola debe ser nuevo. Hay una sola cola por archivo. Espera tres lecturas admisibles en seis segundos, comprueba que no haya otro motor residente y espera el cierre de cada grupo de procesos. El plazo indicado cubre el tiempo acumulado de espera. Los topes de ejecución son 10 minutos para el control del binario original, 60 para las tres repeticiones y 10 por prueba de CLI. Consultá `status.json`, `queue.jsonl` y los registros separados por etapa. Una falla de ejecución interrumpe la secuencia. Un fallo en la respuesta del modelo se conserva como dato.

Cada etapa también puede ejecutarse individualmente, en serie, después de revisar los recursos.

```sh
node bench/rtx3090/run.mjs --gpu --production --out build/control.jsonl
node bench/rtx3090/run.mjs --gpu --reps 3 --pi-compare --out build/native.jsonl
node bench/rtx3090/pi-e2e.mjs --gpu --base --out build/pi-base.json
node bench/rtx3090/pi-e2e.mjs --gpu --out build/pi-all.json
node bench/rtx3090/report.mjs build/native.jsonl build/control.jsonl > build/report.json
```

`run.mjs` sin `--gpu` ejecuta un ensayo de transporte con respuestas prefijadas, excluidas del reporte. Para acotar una ejecución se pueden pasar, por ejemplo, `--cases edit-ts,negative --modes base,bridge`. El material de entrada es sintético y se genera en [cases.mjs](cases.mjs) y [pi-compare.mjs](pi-compare.mjs). Ningún código generado se ejecuta.

## Qué mide cada comparación

| Serie | Tratamiento y control |
| --- | --- |
| `production` | Ejecutable instalado invocado por separado con SREQ estándar. Control de identidad de salida en tres casos cortos. |
| `base` | Ejecutable experimental con las tres opciones desactivadas. Conserva la copia de prompt ordinaria y DFlash2. |
| `transparent` y `stable` | Cada opción por separado. En el historial completo, agrupar sin un recorte solicitado debe conservar las entradas. |
| `immediate` y `batched` | Un agente sintético trunca los resultados antiguos a 80 caracteres. Solo cambia el momento del recorte. |
| `both` y `all` | Compactación transparente con lotes, primero sin puente y luego con puente. |
| `bridge` | Solo cambia la propuesta del borrador al faltar una coincidencia ordinaria. |

Las ediciones cortas y el control aritmético no llevan herramientas, por lo que `all` ejercita solo el puente en esos casos. Los turnos largos usan una historia canónica para que la siguiente entrada no dependa de un error previo. La respuesta ante una recuperación sí depende del modelo y se limita a dos pasadas. Se verifica la referencia, la fuente y el texto de la herramienta. El caso ausente exige responder `MISSING`. El caso mixto termina con seis ediciones después de leer varios resultados.

En el ensayo de 11 turnos hay más de 8192 tokens comunes. El historial generado para las pruebas reproducibles fija las referencias por caso. En Pi se generan referencias aleatorias por sesión, por lo que la tokenización puede variar ligeramente. La política conserva los dos grupos de herramientas más recientes. El lote se vacía al alcanzar cinco recortes, superar cinco esperas o crecer más de 15 % en bytes. Ediciones, reintentos y retrocesos invalidan acumulaciones pendientes. Este experimento solo modifica la entrada de una sesión. La asignación y expulsión de snapshots KV de Qwen4 se mantienen. Las sondas A-B-A aíslan la protección previa del motor alrededor de 4096.

La serie adicional de Pi usa `session.compact()` del SDK instalado en ramas en memoria. Se fuerza el corte con `keepRecentTokens=1` para observar una o tres compactaciones en ejemplos pequeños. Se comparan historial completo, resumen estándar con el modelo local y checkpoint literal. Se usa el mismo motor por un transporte interno para la síntesis de Pi y las consultas. Se mide por separado si el modelo solicita la referencia correcta, si la respuesta final es exacta, y si todas las referencias son recuperables al verificar el archivo al final. Los tiempos de trayectoria incluyen los resúmenes o la recuperación solicitada y excluyen esa auditoría posterior. El ensayo RPC comprueba por separado el camino completo desde la CLI hasta el modelo y su respuesta. Los tres turnos de RPC no fuerzan compactación.

## Cómo leer las métricas

Se descartan los calentamientos. Se invierte el orden de las variantes en la segunda repetición y se reinicia la caché de prefijo al comenzar cada trayectoria experimental. Las medianas se calculan después de sumar los costos de cada trayectoria, incluidas las pasadas de recuperación. Los tiempos completos del banco nativo incluyen proyección, tokenización, envío, generación y decodificación. La carga se mide aparte. La tasa de generación excluye el primer token de cada solicitud y la tasa total divide todos los tokens emitidos por el tiempo completo.

- `lcp` mide la coincidencia de entrada con la solicitud anterior. `cached` mide posiciones restauradas por el motor. Solo `evaluated` cuenta filas de prefill ejecutadas. `verify_tokens` incluye anclas y propuestas rechazadas.
- `bridge_useful` exige al menos un token neuronal provisional y uno copiado aceptados en la misma ronda. `bridge_beyond_dflash` cuenta los aceptados más allá de siete propuestas. La copia ordinaria tiene sus propios contadores. Se comparan los IDs completos, incluida la terminación, solo en trayectorias equivalentes.
- `ttft_ms` mide la primera entrega nativa. `visible_ms` en RPC mide el primer texto de Pi, con la carga inicial incluida en la primera consulta. Cuando hay herramientas el adaptador retiene la respuesta para validarla antes de mostrarla.
- `vram_peak_mib` es de toda la placa, muestreada cada 200 ms. `process_peak_mib` mide solo el motor cada 300 ms. Pueden escaparse picos entre muestras. Los totales de omisiones y verificaciones pueden incluir el mismo resultado en varios turnos.

Las adaptaciones corresponden a [Transparent Context Compaction](https://arxiv.org/pdf/2610.20116v2), [Residency Is Not Enough](https://arxiv.org/pdf/2612.11419v2) y [DraftBridge](https://arxiv.org/pdf/2612.23924v1). La recuperación es directa en la misma rama. El control de prefijos es por sesión y el puente busca una sola continuación sin árbol ni decisión dinámica de coste. Las mediciones son específicas del equipo, modelo, ventana y ejemplos indicados.
