# Auditoría de inferencia local · 11 de diciembre de 2026

Revisión del código de `pproyect` a partir de `5897230` y de los cambios locales en el adaptador Qwen4 y sus pruebas. El objetivo es completar un turno de agente en una sola RTX 3090 de 24 GiB sin perder contexto, repetir acciones ni exceder las reservas de memoria. La revisión cubrió las dos rutas de inferencia principales, sus adaptadores, el modo `-deep`, el arranque y las pruebas asociadas. Los modelos heredados de Maya y el repositorio independiente de llama.cpp quedaron fuera de la revisión interna.

**Conclusión.** El riesgo principal estaba en las discrepancias entre lo que admite cada capa y lo que la siguiente puede procesar. Los errores son reproducibles por tamaño de bloque, orden de eventos y configuración. El código y las pruebas disponibles carecen de evidencia que permita atribuir intención o responsabilidad a un proveedor.

## Hallazgos y correcciones

| Prioridad | Evidencia anterior | Corrección y prueba |
|---|---|---|
| Crítica | Inkling proyectaba hasta 32 filas de logits de una sola vez en una reserva de 16. Un `--chunk` chico también podía dejar sin espacio los registros del verificador. | [Cálculo compartido](../src/ik2/ik2_verify.hpp) de filas, expertos, atención y margen del KV. [Prueba en CPU](../tests/ik2_verify_test.cpp). El costo adicional de pasar de 16 a 32 filas es `16 × n_rows × sizeof(float)` por reserva de logits. |
| Crítica | Qwen4 hacía prefill de todos los IDs aunque superaran el KV reservado. Con DFlash, la última verificación podía quedarse sin espacio y devolver menos tokens que los pedidos. | [El adaptador](../serve/qwen4_runtime.py) verifica el tamaño después de aplicar la plantilla. [El lector nativo](../third_party/qwen4_fast/csrc/serve_request.hpp) vuelve a comprobarlo antes de generar. [Prueba de protocolo](../tests/qwen4_request_test.cpp). |
| Alta | A partir de nueve filas, la proyección Q8 del verificador de Inkling cambiaba de reducción FP32 a dos componentes FP16. El primer desacuerdo de salida apareció en el token 100 de Python. | [La proyección](../src/ik2/ik2_kernels.cu) usa grupos de ocho filas y procesa el resto con la misma reducción que la ruta de un token. [La prueba CUDA](../tests/ik2_kernels_test.cu) compara los anchos 1 a 32, con y sin entradas alternativas. |
| Alta | En un tramo de atención, la última consulta podía quedar fuera del alcance del sesgo relativo y anularlo también para la primera. | El descarte de la tesela usa la consulta más temprana y cada columna aplica su límite. Se comprueba el último desplazamiento válido en FP16 y FP8. |
| Alta | Al partir la atención de Inkling, cada tramo reutilizaba los valores de `sink` del primero. Afecta a bloques donde `T × H / Hkv > 24`. | [El despachador](../src/ik2/ik2_kernels.cu) desplaza también `sink`. [La regresión CUDA](../tests/ik2_kernels_test.cu) contrasta FP16 y FP8 con la solución analítica para 9, 17 y 32 tokens. Pasaron los seis casos en la RTX 3090. |
| Alta | En Qwen4, con 2049 tokens y bloques de 1024, se copiaban las filas 1 a 1023 sobre las filas 0 a 1022 del mismo búfer. En la gama de 14 a 19 GiB, la ruta de 64 filas podía usar espacio de 16. | [El prefill](../third_party/qwen4_fast/csrc/prefill_iq.hpp) usa la dirección inicial del tramo y dimensiona el búfer para ambas rutas. [Prueba de alineaciones y capacidades](../tests/qwen4_prefill_test.cpp). |
| Alta | Qwen4 elevaba un límite explícito de 1 a 4096. Con límite 5 y presupuesto 4 podía generar un sexto token. El reintento por caracteres CJK podía reintroducir una herramienta repetida. El XML completo podía omitir argumentos obligatorios. | [Una política de pedido y reintento](../serve/qwen4_fast_server.py) aplica el mismo límite y las mismas herramientas a ambos intentos. Una llamada incompleta invalida el lote. [Pruebas HTTP y de transporte](../serve/test_qwen4_protocol.py). |
| Alta | En `-deep`, dos llamadas de herramienta truncadas podían formar consenso. El verificador podía exceder el contexto o reemplazar una respuesta completa por un fragmento. La primera pasada borraba el archivo de imagen. | [El selector](../serve/deep_loop.py) admite votos completos, vuelve a calcular el espacio del verificador y conserva la imagen durante las pasadas. Solicitar logprobs ya no reactiva la ponderación deshabilitada. [Pruebas del modo profundo](../serve/test_deep_loop.py). |
| Media | La guía descargaba UD-Q4 y DSpark. El lanzador esperaba otros pesos y un codificador de imágenes. | [El lanzador](../pproyect.sh) elige [texto](inkling2-mini/pproyect-text.json) en una instalación nueva y conserva el perfil con visión cuando están sus tres recursos. [Pruebas de instalación y overrides](../tests/test_pproyect_launcher.py). |

## Diseño recomendado

**Separar la decisión del agente de la ejecución numérica.** La capa HTTP valida el pedido. El adaptador fija el modelo, las herramientas, el esfuerzo y el límite antes del primer intento. El motor recibe IDs y un máximo de salida. Solo el adaptador publica una respuesta validada. En Qwen4 las generaciones de un mismo pedido se serializan y comparten un único reintento. El transporte distingue una respuesta, un rechazo por contexto y una caída del proceso. El servidor empieza a escuchar antes de cargar el tokenizador o iniciar el hijo. En Linux, dos procesos con `SO_REUSEADDR` podían completar `bind` antes de que uno llamara a `listen`. Usar otro puerto sigue permitiendo iniciar otro proceso, por lo que la exclusión entre servicios continúa siendo una condición de despliegue en una GPU.

**Validar antes de ejecutar.** El adaptador comprueba el nombre de la función, el cierre de las etiquetas, los campos obligatorios del primer nivel y las claves extra cuando la lista de propiedades es cerrada y no hay `patternProperties`. El cliente sigue a cargo de validar el esquema completo, incluidos tipos, rangos y objetos anidados, y de autorizar cada acción.

**Expresar el límite donde se usa.** Si el prompt ocupa P posiciones y se piden M tokens, el primer token sale del prefill. Para M mayor que 1, el peor caso de DFlash llega a la última iteración en P + M − 2 y exige ocho posiciones con desigualdad estricta. El pedido cabe si P + M + 7 ≤ max_seq. En generación simple o para M = 1 basta P + M ≤ max_seq. Al cerrar el razonamiento, el token insertado ocupa una posición del mismo presupuesto. Las pruebas ejercitan el límite exacto y el primer rechazo en los dos lenguajes.

**Conservar las dos rutas numéricas.** Inkling usa visitas repetidas, atención por ventanas y DSpark. Qwen4 combina KV, estado recurrente, PLE y DFlash. El punto común útil es el contrato de salida y la medición por turno. Compartir a la fuerza el almacenamiento de esos estados dificultaría el rollback y exigiría demostrar de nuevo la paridad en ambos motores.

**Medir el turno completo.** En [una corrida archivada](../third_party/qwen4_fast/benchmarks/rtx3090/rtx3090_512k_1m_needle.log) el prompt de 511993 tokens tardó 436 s en llegar al primer token y la decodificación alcanzó 134,8 tokens/s. La cifra de decodificación por sí sola dice poco sobre la espera del usuario. Cada `REQ` de Qwen4 reinicia el estado. La continuación por presupuesto puede volver a procesar todo el prompt incluso si el razonamiento ya había cerrado. SSE entrega el resultado al terminar y `usage` describe el intento devuelto. El servicio aún carece de cancelación nativa, plazo máximo por generación y reutilización de prefijos.

## Orden de trabajo y criterios de aceptación

1. **Ampliar las pruebas de paridad.** El caso de Python con ventanas de 16 y 32 ya coincide con la referencia en la RTX 3090. Conservar este caso y agregar un cambio de slot con restauración efectiva. En Qwen4, investigar la divergencia del token 166 con 500.000 tokens de entrada y repetir a capacidad completa. Una sola diferencia invalida la afirmación de paridad para ese caso.
2. **Reducir el costo de las continuaciones largas.** Probar primero un solo prefijo residente por motor. Admitir únicamente una extensión exacta del estado confirmado. Si cambian modelo, plantilla, configuración o IDs del prefijo, rehacer el prefill. En Qwen4 verificar también GDN, PLE, las colas de atención y el contexto del drafter. Comparar contra el modo sin caché en el segundo turno y tras una divergencia. Adoptarlo solo si conserva los IDs y reduce la mediana y el percentil 95 de latencia sin agotar RAM ni VRAM.
3. **Separar progreso, cancelación y respuesta final.** Para reducir la espera visible hace falta un protocolo nativo que identifique el pedido y admita progreso, cancelación y fin. Probar desconexión durante prefill, generación y reintento. La siguiente solicitud debe recibir solo sus propios tokens. Retener las herramientas hasta validar el lote completo.
4. **Evaluar calidad con tareas reproducibles.** Versionar prompts, semillas, criterios de éxito y resultados por ejemplo antes de promover `-deep` como predeterminado. Medir acciones correctas, tiempo hasta la respuesta útil y memoria. Los puntajes de revisores y las cifras de MMLU-Pro del comentario original carecen de una corrida reproducible adjunta en este repositorio.

## Verificación inicial en CPU y compilación

En Linux con Python 3.12, GCC 16 y CUDA 13.5 se compilaron `maya-ik2`, `ik2_kernels_test` y `qwen4_fast_iq` para `sm_86` en un directorio aislado. Los tres controles C++ de CPU pasaron también con UBSan. Las pruebas HTTP usan respuestas guionadas. Una comprobación adicional usó el tokenizador local de Qwen4 con un proceso de prueba y verificó ambos modos de razonamiento. Los [pasos de CI](../.github/workflows/tests.yml) mantienen los controles sin GPU.

La prueba A/B en CPU usó el mismo pedido HTTP y un generador simulado sobre `5897230` y el código de trabajo. Para `max_tokens=1`, el proceso recibía 4096 y ahora recibe 1. Con `max_tokens=5` y `reasoning_budget_tokens=4`, el adaptador anterior devolvía 6 IDs y el actual devuelve 5. En la corrida general de servidor pasaron 1074 pruebas y se omitieron 35. En la de herramientas e instalación pasaron 1110 y se omitieron 41. La primera corrida de herramientas falló en la prueba de entorno Metal porque el proceso de prueba definía `CUDA_VISIBLE_DEVICES` como cadena vacía. Se repitió la suite completa con esa variable ausente. Las dos pruebas del lanzador pasaron. Tras la última revisión se ejecutaron las 124 pruebas específicas de Qwen4, Inkling, modo profundo, herramientas y logprobs, todas satisfactorias.

## Validación posterior en GPU · 11 de diciembre de 2026

NVIDIA GeForce RTX 3090 de 24 GiB, límite de potencia de 310 W, controlador 620.85.02 y CUDA 13.5. Compilación Release para `sm_86`. Se detuvo el servicio de usuario Qwen4 y se ejecutó un solo motor por vez. El escritorio permaneció activo. Las pruebas con instrumentación numérica se separaron de las de velocidad.

### Inkling 2 Mini · medición inicial

Se usaron los pesos Maya-L Uncensored NVFP4 y el [perfil local](inkling2-mini/pproyect.json) con KV FP8, bloques de 4096 y contexto de 131072. La comparación usa el mismo modelo cuantizado como referencia y mide la equivalencia entre rutas de ejecución. No mide fidelidad a pesos BF16.

- Pasaron las 554 comprobaciones de `ik2_kernels_test`. En las seis pruebas de atención dividida para 9, 17 y 32 posiciones en FP16 y FP8, el peor error representó el 2 % de la tolerancia.
- Con la misma secuencia forzada, el binario anterior de la máquina y el recompilado produjeron exactamente los mismos 3.200.928 logits FP32 en la ruta sin especulación (16 filas de 200.058). En un control distinto, `IK2_BLOCK_CHECK=4` comparó `fast_block` con `forward`. El máximo absoluto de la diferencia fue 1,5746. El token ganador coincidió en las 32 filas.
- **Antes de la corrección, la paridad greedy falló con ventanas máximas de 16 y 32.** Con un máximo de 8 coincidieron los 928 IDs de las ocho solicitudes. Con 16 coincidieron siete de ocho secuencias. Con 32 coincidieron trece de dieciséis, contando las repeticiones y el calentamiento. La primera divergencia fue siempre el token 100 del pedido de Python, ID 30 en la referencia e ID 13 en la ruta híbrida. Se reprodujo tres veces con 32. Para reproducir el caso, usar la plantilla local con esfuerzo `none`, temperatura 0, semilla 1 y 128 tokens de salida. El único mensaje de usuario fue `Write a Python function to topologically sort a graph. Include type hints, a docstring, example usage, and unit tests for cycles and disconnected components.`
- En el perfil con máximo de 32, el prompt de 65.535 tokens tardó 17,874 s en procesarse y aceptó 3 de 3 propuestas. Al extenderlo a 65.536, reutilizó 65.535 posiciones y dejó de proponer. Las dos respuestas de 32 tokens coincidieron con la referencia. Una solicitud separada terminó por EOS en el token 33.
- Alternar pedidos cortos no produjo restauraciones desde otros slots en estas corridas. La prueba de cambio de slot con reutilización efectiva queda pendiente.

### Inkling 2 Mini · verificación de la corrección

**Los máximos de 8, 16 y 32 reprodujeron los 2.177 IDs y los motivos de cierre de la referencia en 18 solicitudes por configuración.** Incluyen el calentamiento, tres repeticiones de cuatro tareas, dos entradas largas, dos pedidos con distinto límite para verificar EOS y una edición de 384 tokens. Se usó el mismo perfil NVFP4 y KV FP8, sin cambiar su máximo predeterminado de 32. La comparación se limita a estas entradas y a generación greedy.

Para aislar el cambio se generaron dos binarios con el mismo código de prueba, uno enlazado con los kernels anteriores y otro con los corregidos. Con los anteriores fallaron 50 de 604 comprobaciones CUDA. Hubo 24 anchos afectados en cada una de las dos pruebas Q8 y dos fallos en el límite del sesgo relativo. Con los corregidos pasaron las 604. El ejemplo de Python ocupa 46 tokens de entrada y 128 de salida. Queda dentro del alcance de 1.024 posiciones del sesgo en todas las capas, lo que permite separar ese defecto del cambio de aritmética en Q8.

En la prueba de modelo se usó el mensaje de Python indicado arriba, con el [perfil local](inkling2-mini/pproyect.json), `--serve`, `--eos 200006,199999`, `temperature=0`, `seed=1`, `IK2_SLOT_KEEP=0`, `IK2_SUFFIX=0`, `IK2_HYBRID_NGRAM=1` e `IK2_STATS=1`. La referencia omitió `--draft`. Con los kernels anteriores y `IK2_HYBRID_MAX_T=32`, las tres repeticiones eligieron 13 en el token 100. Tras la corrección las tres de 16 y las tres de 32 eligieron 30 y coincidieron en toda la secuencia. El campo `max_T` de la estadística `hybrid_ngram4` confirmó que se verificaron las 16 y 32 posiciones respectivamente. El verificador conserva la ventana completa en una llamada a `fast_block`. Las proyecciones Q8 procesan las filas de ocho en ocho, con una última operación para las filas sobrantes si las hay.

En las tres configuraciones, al extender la entrada de 65.535 a 65.536 tokens se reutilizaron 65.535 posiciones y se desactivaron las propuestas. La solicitud con límite de 96 terminó por EOS al generar 33 tokens. Las entradas largas prueban el límite de contexto del borrador. Las ventanas máximas se ejercitaron con Python y la edición de 384 tokens.

Medianas de decodificación en tokens/s de tres corridas de 128 tokens, calculadas como 127 dividido por el tiempo posterior al primer token en segundos. La columna indica el máximo configurado. Cada pedido puede usar ventanas menores.

| Tarea | Sin especulación | Máximo 8 | Máximo 16 | Máximo 32 |
|---|---:|---:|---:|---:|
| Prosa en español | 123,9 | 129,2 | 124,9 | 127,3 |
| Python | 127,1 | 154,3 | 143,0 | 141,4 |
| JSON | 126,8 | 158,1 | 154,7 | 157,1 |
| Edición de código | 125,7 | 154,9 | 149,3 | 143,6 |

El máximo de 8 tuvo la mayor mediana en las cuatro tareas de 128 tokens. En la edición de 384 tokens, los máximos de 16 y 32 dieron 163,2 y 167,2 tokens/s en una corrida cada uno. En Python con máximo 32, la mediana de los kernels anteriores fue 135,7 tokens/s con una salida distinta. Las tres muestras por tarea no permiten atribuir diferencias pequeñas de velocidad al cambio de código.

El binario local `build/maya-ik2` se actualizó con el ejecutable validado para `sm_86` (SHA-256 `745a9a6b2810b48ca9702cbc7061ef63ccf04b9dbd63d1fbe9b1bf687688bc18`). El pico de memoria de toda la GPU observado cada segundo fue 22.498 MiB. Una comprobación inicial de RAM interrumpió el primer intento antes de cargar Inkling. La corrida completa usó `IK2_HOST=mmap`, un motor por vez y duró 5 min 16 s. Al terminar se restableció Qwen4. Tanto `/health` como `/v1/chat/completions` devolvieron HTTP 200 y la consulta de 19 + 23 produjo `42`.

### Qwen4-35B-A3B

Se usó el mismo paquete local que consume el servicio, con DFlash2 Q4, KV INT8, contexto reservado de 524.544, bloques de entrada de 1.024 y verificación hasta 64. Los 10.240 expertos quedaron en la GPU. La prueba posterior de 500.000 tokens se detalla al final del informe.

- **Precisión numérica.** Para observar los valores que el kernel normalmente reduce al token ganador, una compilación de diagnóstico guardó en FP32 cada acumulador de salida antes de la reducción. En edición de código (440 tokens de entrada) y en entradas de 2.047, 2.048 y 2.049 tokens, se compararon las primeras 32 posiciones generadas y todo el vocabulario. Coincidieron los 31.784.960 valores de ambas rutas. Todos los valores fueron finitos y el error absoluto máximo fue 0. El máximo de cada fila reprodujo el ID elegido por el ejecutable sin instrumentación.
- **Generación.** El ejecutable normal comparó las dos rutas con `--mode hybrid-both --max-seq 524544 --kv int8 --max-new 128 --stop-ids ''`. Los 2.816 IDs coincidieron, incluidos 128 de calentamiento y 2.688 de medición. Se comparó cada secuencia completa y se verificó la repetibilidad de las tres corridas.
- **Contexto.** En entradas de 2.047, 2.048 y 2.049 tokens, las medianas híbridas hasta el primer token fueron 437, 437 y 444 ms. El prefill alcanzó 4.685, 4.690 y 4.619 tokens/s, respectivamente.

### Rendimiento de los motores · medición inicial

Medianas de tres corridas por tarea en tokens/s de decodificación, con el modelo residente. Se dividen 127 tokens por el tiempo de generación posterior al primer token. Las plantillas y los tokenizadores son los propios de cada motor. En Inkling el máximo híbrido fue 32. El resultado de Python incluye la divergencia indicada arriba y no es una aceleración a salida idéntica.

| Tarea | Qwen4 sin especulación | Qwen4 híbrido | Inkling sin especulación | Inkling híbrido |
|---|---:|---:|---:|---:|
| Prosa en español | 157,8 | 165,4 | 120,9 | 121,6 |
| Python | 154,1 | 269,5 | 121,8 | 133,0 |
| JSON | 153,9 | 236,6 | 115,9 | 150,2 |
| Edición de código | 155,4 | 328,4 | 122,7 | 146,0 |

Con muestreo de un segundo, la ocupación máxima observada de toda la GPU, incluido el escritorio, fue 22.735 MiB para Qwen4 y 22.410 MiB para Inkling. La temperatura máxima observada fue 71,3 °C. La primera carga con ventana de 16 agotó el plazo de 75 segundos. Se repitió la prueba completa y se excluyeron los tiempos de carga del cálculo de velocidad.

### Servicio Qwen4 después del reinicio

El protocolo nativo rechazó una reserva fuera del contexto y un ID fuera de vocabulario. Sin reiniciar el proceso, el pedido siguiente devolvió un solo token y otro terminó por EOS. Se instaló el binario normal de Qwen4 para `sm_86` y se conservó el anterior. La unidad de systemd, los pesos y el perfil de contexto no cambiaron. El hash SHA-256 del ejecutable en ejecución coincide con el del binario medido (`5a23bb9a5032789b698687cdf10d784ef960dd295a2d900aeb2b4724ea2a63e4`). El binario de Inkling se evaluó en un directorio aislado.

El servicio se detuvo a las 19:52:32 y volvió a responder en `/health` a las 20:03:36, hora de Mendoza. La interrupción fue de 11 min 4 s. Pasaron los 10 controles funcionales antes y después, incluidos un dato insertado en 650 registros y una llamada tipada a una herramienta simulada. Se probó también el límite de un token con razonamiento activado. La muestra es una comprobación funcional local y no estima la precisión general del modelo.

Las 13 respuestas HTTP de 128 tokens, incluida la de calentamiento, reprodujeron exactamente el texto anterior en las dos pasadas posteriores. La mediana de latencia de las 12 solicitudes medidas pasó de 532,4 ms a 561,3 ms inmediatamente después del reinicio (+5,4 %) y a 542,5 ms en una segunda pasada (+1,9 % respecto de la inicial). Estas mediciones incluyen serialización, prefill y generación. El equipo tenía otras cargas activas y la muestra es pequeña, por lo que no se puede atribuir la diferencia al binario.

## Uso desde 120.000 tokens · 11 de diciembre de 2026

Se midieron solicitudes HTTP locales en la RTX 3090 con temperatura cero y razonamiento desactivado. El contexto incluye el historial renderizado, la plantilla y el espacio para la respuesta. Los máximos de 8, 16 y 32 controlan cuántos tokens se verifican juntos. En los perfiles habituales de Inkling la especulación se desactiva desde 65.536 posiciones. El contador de propuestas fue cero en todos los turnos largos medidos.

### Inkling 2 Mini

El [perfil largo opcional](inkling2-mini/pproyect-long.json) usa Maya-L NVFP4, KV FP8, bloques de 4.096 y solo texto. Se selecciona con `./pproyect.sh --config docs/inkling2-mini/pproyect-long.json` con la GPU libre. Al omitir el borrador deja espacio para 196.608 posiciones. Para una entrada renderizada de 120.000 quedan 76.608 posiciones disponibles. El perfil habitual conserva su límite de 131.072.

En la primera prueba, `/tokenize` contó 122.880 tokens y el motor recibió 122.882. Faltaban los marcadores de inicio de respuesta de Inkling. [El adaptador](../serve/server.py) ahora incluye la misma apertura en `/tokenize`, `/api/tokens` y la generación. [La prueba](../serve/test_inkling2_frontend.py) compara los IDs y el espacio disponible con y sin razonamiento y con una llamada de herramienta obligatoria. También pasaron las 360 pruebas seleccionadas del servidor, las plantillas, el transporte, el modo profundo y el lanzador.

Con el perfil largo, una conversación de cinco turnos incorporó registros sintéticos de pedidos y doce claves de revisión de seis dígitos en distintas partes del texto. En cuatro turnos se pidieron tres claves diferentes y se verificaron las doce en el orden solicitado. El turno de código midió la generación de 256 tokens hasta el límite. No se evaluó la corrección del programa generado.

| Entrada total | Reutilizados | Nuevos | Lectura del motor | Tiempo HTTP | Resultado |
|---:|---:|---:|---:|---:|---|
| 122.880 | 0 | 122.880 | 40,01 s | 40,25 s | 3 de 3 claves |
| 125.952 | 122.889 | 3.063 | 1,38 s | 4,25 s | 256 tokens a 91,3 tokens/s |
| 130.816 | 126.207 | 4.609 | 2,13 s | 2,28 s | 3 de 3 claves |
| 163.840 | 130.825 | 33.015 | 15,00 s | 15,17 s | 3 de 3 claves |
| 196.352 | 163.849 | 32.503 | 16,49 s | 16,68 s | 3 de 3 claves |

Se hizo una pasada por perfil. La primera entrada de 122.880 se procesó desde cero. Las siguientes aprovecharon la caché de la conversación. Los tres primeros textos y motivos de cierre coincidieron con la configuración Maya-L de 131.072 sin cargar visión. En ambos perfiles se admitió reservar las últimas 256 posiciones y se rechazó pedir 257 con HTTP 400 y `context_length_exceeded`. Los máximos de VRAM observados cada segundo, incluido el escritorio, fueron 22.417 MiB en el perfil habitual y 22.467 MiB en el largo.

### Qwen4 en el servicio local

Dos pedidos independientes usaron el servicio con KV INT8 y reserva de 524.544 posiciones. Se buscaron tres claves distintas por pedido cerca del 5 %, 50 % y 95 % de la entrada. Se verificaron las seis y el conteo de la plantilla coincidió con `usage.prompt_tokens`. Las dos entradas se procesaron completas.

| Entrada | Salida HTTP | Lectura | Tiempo HTTP | Resultado |
|---:|---:|---:|---:|---|
| 196.608 | 20 | 3.663,6 tokens/s | 54,26 s | 3 de 3 claves |
| 262.144 | 512 | 3.670,9 tokens/s | 73,99 s | 3 de 3 claves y generación de código a 269,2 tokens/s |

Estas mediciones verifican acceso a datos puntuales y capacidad en las entradas ensayadas. Con DFlash activo y más de un token de salida, el servicio reserva siete posiciones adicionales. El máximo configurado de 524.544 no se agotó en esta prueba.

Después de las pruebas se restableció el servicio Qwen4. Respondieron con HTTP 200 tanto `/health` como `/v1/chat/completions`. La consulta de 19 + 23 devolvió 42.

## Qwen4 con 500.000 tokens de entrada · medición inicial del 11 de diciembre de 2026

**Las dos solicitudes iniciales procesaron exactamente 500.000 tokens cada una y recuperaron los 24 folios correctos en el orden solicitado.** Se usó el servicio local de Qwen4-35B-A3B con KV INT8, DFlash2 Q4, temperatura cero y razonamiento desactivado, en una RTX 3090. Se verificó el conteo en el tokenizador local con la plantilla de chat, en `usage.prompt_tokens` y en el registro nativo `[SERVE]`. Hubo un solo procesamiento por solicitud y ambas devolvieron HTTP 200.

| Entrada | Folios exactos | Lectura (tokens/s) | Lectura estimada | Salida HTTP | Generación (tokens/s) | Tiempo HTTP |
|---|---:|---:|---:|---:|---:|---:|
| Código del proyecto | 12/12 | 3.200,1 | 156,25 s | 145 | 203,5 | 158,39 s |
| Registro de pedidos | 12/12 | 3.090,9 | 161,77 s | 1.024 | 237,2 | 167,32 s |

La primera entrada combinó código de Inkling, pruebas CUDA y código de DS4. La segunda usó registros sintéticos de pedidos. Cada entrada contenía doce números de ocho cifras, cada uno presente una sola vez. Al final se pidieron por nombre en un orden distinto al de aparición. Las primeras doce líneas de cada respuesta coincidieron literalmente con las esperadas. En la segunda solicitud también se pidió generar código para extender la medición. La respuesta llegó al límite de salida y la calidad del programa quedó fuera de la evaluación. La puntuación mide recuperación puntual en dos documentos.

Cada solicitud se procesó desde cero. El [motor](../third_party/qwen4_fast/csrc/engine_iq.cu) mide la lectura hasta el primer ID y la generación desde el segundo. Las duraciones de lectura se calcularon a partir de las tasas registradas. El servidor entrega la respuesta al terminar. En la primera solicitud, el motor contó además un token de fin que la API excluye del uso. En la segunda, la lectura ocupó el 96,7 % de la latencia HTTP y la generación llevó unos 4,31 s.

Durante las dos solicitudes iniciales, `nvidia-smi` tomó 651 muestras a intervalos de 500 ms. La utilización media de la GPU fue de 99,0 % y 99,3 %, respectivamente. El máximo de memoria observado en toda la placa fue de 22.911 MiB. La temperatura máxima fue de 75,22 °C. El motor reservó 524.544 posiciones. Con una entrada de 500.000 y siete posiciones adicionales para DFlash, el límite de salida solicitado puede llegar a 24.537 tokens. Se ensayaron hasta 1.024.

### Comparación nativa con y sin especulación

Se pausó el servicio y se ejecutó su mismo binario en modo `hybrid-both`, con los 500.000 IDs del registro de pedidos y 1.024 tokens de salida por ruta. Se reprodujo el procesamiento de la solicitud HTTP hasta el envío al motor y se comparó cada ID de entrada con el archivo de la prueba. Coincidieron todos. La GPU alojó los 10.240 expertos. Cada ruta reinició el estado antes de leer el documento.

| Ruta | Hasta el primer ID | Lectura (tokens/s) | Generación (tokens/s) | Folios correctos |
|---|---:|---:|---:|---:|
| Sin especulación | 147,044 s | 3.400,3 | 126,6 | 12/12 |
| Híbrida | 148,185 s | 3.374,2 | 224,9 | 12/12 |

**La versión inicial falló la prueba de paridad exacta.** Coincidieron los primeros 165 IDs, incluidos todos los folios. Después del título `## Programa Python`, en el token 166 la referencia eligió el ID 318 y agregó ` (solo biblioteca estándar)`. La ruta híbrida eligió el ID 271 y continuó con dos saltos de línea. Los programas también difieren. La relación de velocidades de generación fue 1,78× para estas salidas distintas. Comparar las posiciones posteriores al primer desacuerdo no mide cuántos errores independientes cometió cada ruta.

### Repetición tras reiniciar el servicio

Tras restaurar Qwen4 se reenvió el mismo cuerpo HTTP del registro de pedidos. Volvió a procesar los 500.000 tokens y acertó 12 de 12 folios en 153,38 s. Leyó a 3.385,6 tokens/s y generó 1.024 tokens a 225,5 tokens/s. El texto completo cambió frente a la primera respuesta HTTP. El texto de esta repetición coincidió con el de la ruta nativa híbrida. La primera respuesta HTTP había comenzado directamente con los folios y los dos pases nativos incluyeron un título antes de ellos. Las pruebas no aíslan la causa de esas diferencias. En las tres solicitudes HTTP se observaron hasta 22.915 MiB de VRAM y 75,22 °C. En el control nativo el máximo observado fue de 23.003 MiB. El control de salud final dio HTTP 200 y una solicitud independiente respondió 42 a 19 + 23.

Los [resultados por folio y por ejecución](qwen4-500k.json) incluyen las posiciones en la entrada, las tasas del motor, las muestras agregadas de GPU y las huellas SHA-256 de solicitudes y secuencias. La comparación usa los mismos pesos cuantizados en ambas rutas. Quedan fuera la fidelidad a BF16 y la exactitud general de razonamiento.

## Qwen4 con 500.000 tokens tras la corrección · 11 de diciembre de 2026

**Las dos comparaciones en la RTX 3090 reprodujeron los 1.024 IDs originales de la referencia sin especulación.** El token 166 fue el ID 318 en las cuatro salidas. También coincidió la última fila normalizada de 8.192 componentes BF16 de cada uno de los 489 bloques de entrada entre ambas rutas. El bloque final tenía 288 tokens. Se compararon puntos de control, sin copiar todas las activaciones del modelo.

Se mantuvieron los mismos 500.000 IDs del registro de pedidos, los pesos cuantizados, KV INT8, DFlash2 Q4, la búsqueda de coincidencias en el contexto y el límite de 524.544 posiciones. Se hicieron dos cargas independientes. La primera procesó antes un control de 16.384 tokens que también dio paridad en 1.024 salidas. En la segunda, el registro de 500.000 tokens fue la primera entrada. Las dos compilaciones tenían el mismo código CUDA y se diferenciaban en el manejo de la CLI sin borrador y los mensajes de comparación.

| Ejecución | Ruta | Primer ID | Lectura (tokens/s) | Generación (tokens/s) |
|---|---|---:|---:|---:|
| Con un control previo | Sin especulación | 160,517 s | 3.114,9 | 117,6 |
| Con un control previo | Híbrida | 150,336 s | 3.325,9 | 209,6 |
| Proceso recién iniciado | Sin especulación | 146,954 s | 3.402,4 | 126,6 |
| Proceso recién iniciado | Híbrida | 148,038 s | 3.377,5 | 210,2 |

El servicio recibió tres solicitudes consecutivas con temperatura cero y razonamiento desactivado. La primera y la última tenían el mismo cuerpo HTTP. Ambas reprodujeron exactamente el texto de la referencia nativa al decodificar los IDs y recortar espacios exteriores. La respuesta al documento de código también coincidió con la obtenida antes de la corrección.

| Entrada de 500.000 tokens | Folios en orden | Salida HTTP | Lectura (tokens/s) | Generación (tokens/s) | Total HTTP |
|---|---:|---:|---:|---:|---:|
| Pedidos tras el reinicio | 12/12 | 1.024 | 3.395,2 | 209,8 | 154,03 s |
| Código del proyecto | 12/12 | 145 | 3.297,6 | 248,0 | 153,48 s |
| Mismos pedidos después del código | 12/12 | 1.024 | 3.369,9 | 210,2 | 154,37 s |

La lectura de contexto consumió casi todo el tiempo HTTP. Las tasas de generación cuentan a partir del segundo ID. En la respuesta de código el motor emitió además un ID de fin, que HTTP descarta. La salida sobre pedidos alcanzó el tope de 1.024 tokens. Se evaluaron la coincidencia de secuencias y la recuperación de los 24 folios únicos. No se evaluó si el programa generado estaba completo ni la fidelidad a un modelo BF16. Los [resultados y huellas](qwen4-500k-parity.json) incluyen las dos ejecuciones nativas, el muestreo de GPU y los controles del servicio.

### Qué se corrigió

- En la [compuerta PLE](../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh) el primer grupo de hilos podía sobrescribir el valor de la compuerta al iniciar la reducción de RMS antes de que todos los grupos lo leyeran. Se reservó un escalar independiente para la compuerta. La proyección opcional `--cvec` ahora sincroniza antes de volver a usar su memoria compartida.
- La [verificación y la confirmación de tokens](../third_party/qwen4_fast/csrc/engine_iq.cu) usan la misma recurrencia GDN en FP32 que la generación de a un token. Antes, las verificaciones de 64 tokens o más y las confirmaciones de 32 o más podían redondear resultados intermedios a BF16 mediante WY. Se conserva WY para procesar la entrada larga. Las ventanas especulativas siguen habilitadas hasta 64 en esta GPU.
- El cargador lee en bloques de hasta 64 MiB, agrupa expertos sin reservar una capa completa en RAM y permite que Linux descarte las páginas de los pesos que ya leyó. El primer intento de prueba se interrumpió por falta de RAM durante la carga. Con el cambio, el pico de la unidad de prueba pasó de 15,2 a 12,6 GiB y la ejecución terminó. No se cambiaron las protecciones de memoria.

La [prueba aislada de PLE](../tests/qwen4_ple_test.cu) exige 0,5 a la salida de la compuerta y 1 tras la normalización. Con el código anterior, Compute Sanitizer detectó dos errores de carrera en los dos primeros lanzamientos y se observó 0,0220947 en lugar de 1. Tras la corrección, detectó cero errores en los mismos lanzamientos y pasaron las verificaciones numéricas con lotes de 1, 8, 288 y 1.024. Se corrigieron PLE y GDN juntos en la prueba completa. El ensayo aislado demuestra el defecto de PLE y no determina por sí solo la causa de cada token distinto.

### Cómo reproducir la comparación

El [generador y verificador](../tests/qwen4_500k.py) reconstruye el registro sintético de pedidos, comprueba la huella de los 500.000 IDs con la plantilla de chat y escribe el cuerpo HTTP y los IDs nativos. Se usaron Transformers 5.27.1 y Tokenizers 0.23.3. El control nativo requiere la GPU libre, RAM suficiente para la tabla PLE y el servicio detenido. Después de la comparación se puede levantar el servicio para repetir la misma entrada por HTTP.

```bash
python3 tests/qwen4_500k.py "$TOKENIZER" "$DIR"
third_party/qwen4_fast/qwen4_fast_iq \
    --model "$MODEL" --ple-gguf "$PLE" --dflash "$DFLASH" \
    --max-seq 524544 --kv int8 --mode hybrid-both --stop-ids 248044,248046 \
    --ids-file "$DIR/orders.ids" --max-new 1024 > "$DIR/parity.log"
python3 tests/qwen4_500k.py "$TOKENIZER" "$DIR" --log "$DIR/parity.log"
```

El modo `hybrid-both` devuelve un estado de error si cambia la última fila normalizada de algún bloque de entrada o si difieren los IDs o la longitud de la salida. La captura de filas solo se activa en las comparaciones. El verificador también exige los doce folios en orden y acepta uno o más argumentos `--response` para comparar respuestas HTTP guardadas con el texto nativo.

## Qwen4 prefijos compartidos

Pruebas del 12 de diciembre de 2026 en una RTX 3090. El servicio mantuvo los pesos de Qwen4-35B-A3B, los 10.240 expertos en VRAM, el máximo de 524.544 tokens, KV INT8 y DFlash2 Q4. Los **4.813 IDs de salida** de las 17 solicitudes coincidieron con la versión anterior. Ocho solicitudes usaron contextos largos. Los [datos por ejecución](qwen4-prefix-gpu.json) incluyen las huellas de ambos binarios, los IDs de entrada y salida, los tiempos y las muestras de GPU.

### Rendimiento del motor

Cada tamaño tiene dos preguntas sobre el mismo documento de pedidos. A pide los doce folios en un orden y B los pide en el orden inverso. Los pares comparten 119.940 y 499.901 tokens iniciales. Las cuatro respuestas de referencia fueron distintas y acertaron todos los folios. Las pruebas usan generación determinista, razonamiento desactivado y un único motor a la vez. Se mide desde el envío de los IDs hasta recibir la salida nativa completa, sin contar la carga del modelo.

| Tokens | Consulta | Antes | Después | Prefijo recuperado | IDs de salida coincidentes |
|---:|---|---:|---:|---:|---:|
| 120.000 | A en frío | 29,65 s | 28,00 s | 0 | 146/146 |
| 120.000 | A repetida | 29,65 s | 1,30 s | 117.760 | 146/146 |
| 120.000 | B tras A | 29,90 s | 1,32 s | 117.760 | 146/146 |
| 500.000 | A en frío | 153,06 s | 129,47 s | 0 | 1.024/1.024 |
| 500.000 | A repetida | 153,06 s | 5,52 s | 497.664 | 1.024/1.024 |
| 500.000 | B tras A | 152,87 s | 5,02 s | 497.664 | 1.024/1.024 |

La referencia de A en frío se usa también para la fila de A repetida. Antes se procesaba la entrada completa en cada solicitud. Para A con 500.000 tokens, la lectura en frío pasó de 3.376,6 a 4.012,8 tokens/s y la generación de 209,8 a 215,2 tokens/s. La lectura de los 2.336 tokens restantes al cambiar a B tardó 0,671 s. Son tiempos observados en esta máquina, con una pasada en frío por configuración. Las salidas de pedidos a 500.000 alcanzaron el límite de 1.024 tokens. La comparación verifica paridad con el modelo cuantizado y recuperación de datos en estos ejemplos. No mide fidelidad a BF16 ni la calidad general del programa generado.

### Servicio HTTP

| Entrada | Tokens | Reutilizados | Lectura hasta el primer ID | Respuesta completa | Salida HTTP |
|---|---:|---:|---:|---:|---:|
| Pedidos A en frío | 120.000 | 0 | 27,378 s | 28,40 s | 145 |
| Pedidos B tras A | 120.000 | 117.760 | 0,559 s | 1,48 s | 145 |
| Pedidos A tras B | 120.000 | 117.760 | 0,560 s | 1,50 s | 145 |
| Pedidos A en frío | 500.000 | 0 | 124,688 s | 130,56 s | 1.024 |
| Pedidos B tras A | 500.000 | 497.664 | 0,666 s | 6,45 s | 1.024 |
| Pedidos A tras B | 500.000 | 497.664 | 0,671 s | 6,86 s | 1.024 |
| Código en frío | 500.000 | 0 | 127,893 s | 130,28 s | 145 |
| Mismo código repetido | 500.000 | 497.664 | 0,678 s | 2,75 s | 145 |

Las ocho consultas devolvieron HTTP 200 y los doce folios en el orden solicitado. Las respuestas de pedidos coincidieron con el texto de referencia decodificado. Para el código se usó la entrada de la prueba del 11 de diciembre y se comparó con la respuesta completa guardada entonces. El tiempo HTTP incluye tokenización, envío, lectura y generación. El motor contabiliza también el ID de fin que la API quita del texto. Las solicitudes sobre código y las de 120.000 tokens terminaron por el ID de fin.

Durante estas solicitudes se observaron hasta 23.076 MiB de VRAM total ocupada y 75,75 °C en la GPU.

La compilación final ajustó el cálculo de la memoria disponible con `--force-vram-mb`. El servicio no usa ese límite simulado. Se probó el cálculo del límite en CPU y se comprobó por SHA-256 que el código CUDA compilado para la RTX 3090 permaneció idéntico. Tras reiniciar el servicio se repitieron A y B por HTTP. Las cuatro respuestas volvieron a coincidir con sus referencias. Los tiempos fueron 28,33 y 1,53 s con 120.000 tokens, y 130,77 y 5,84 s con 500.000. La comprobación de salud y la consulta de control devolvieron HTTP 200.

### Alcance y funcionamiento

- El [motor](../third_party/qwen4_fast/csrc/engine_iq.cu) guarda un punto de control de la solicitud anterior en el proceso de servicio. Los IDs se comparan uno por uno. Una consulta puede cambiar de pregunta o agregar historial conservando la parte inicial. El cliente sigue enviando el chat completo. El servidor genera cada respuesta de nuevo.
- Con bloques de 1.024 y DFlash, la posición guardada es el mayor múltiplo de 1.024 que deja al menos 2.048 tokens al final. Los grupos KV y sus escalas permanecen en su sitio. Se reservan unos 63 MiB de VRAM para GDN, PLE y la cola del índice de atención, más los IDs del prefijo en RAM. Se recalcula la ventana completa de DFlash y se omiten las copias de activaciones externas a esa ventana.
- Cambiar un ID anterior al punto de control, acortar la entrada hasta necesitar filas anteriores, intercalar una consulta incompatible o reiniciar el proceso invalida la reutilización. Se probaron estos casos y la extensión a través de un límite de bloque. El motor usa la ruta sin caché si falta VRAM por encima de la reserva. El perfilado de expertos y las comparaciones nativas pareadas mantienen las entradas independientes.
- El punto de control es compartido por el proceso. Para desactivarlo, el servidor Python y el binario aceptan `--no-prefix-cache`. En los registros, `cached` cuenta los IDs reutilizados y `evaluated` los recalculados. La tasa `pf` usa solo los recalculados, `prefill_ms` mide la lectura hasta el primer ID y `usage.prompt_tokens` sigue contando la entrada completa.
- La [selección de atención](../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh) reparte intervalos contiguos entre los grupos de hilos y conserva el desempate por índice. La lectura en frío reutiliza temporalmente el espacio de resultados parciales de los expertos para procesar hasta 128 consultas simultáneas. Las puntuaciones conservan el orden de las operaciones de cada tesela. A 500.000, la selección aislada para 128 consultas sintéticas pasó de 1.442 a 315 µs frente al fraccionamiento anterior. Para 1 y 8 consultas sintéticas fue más lenta, de 58 a 104 µs y de 71 a 104 µs. La generación completa mejoró en ambos documentos de pedidos ensayados.
- La referencia CPU inicial suponía que la división rápida de CUDA de 255 entre 255 daba exactamente uno. En la GPU dio 0,99999994. Los dos kernels CUDA eligieron los mismos índices incluso en ese caso. La [prueba de selección](../tests/qwen4_qsa_test.cu) usa una escala binaria exacta y cubre empates, ceros, grupos parciales y posiciones cercanas al límite.

### Reproducción de la prueba larga

El [generador de pruebas](../tests/qwen4_prefix_cases.py) escribe los cuerpos HTTP, los IDs y las secuencias de solicitudes nativas. Para comprobar la caché con un único ejecutable, usar los pesos locales en las variables indicadas y una GPU libre, con el servicio detenido. Ejecutar los dos procesos en serie. Para comparar versiones se puede usar el binario de referencia sin caché en la primera ejecución.

```bash
python3 tests/qwen4_prefix_cases.py "$TOKENIZER" "$DIR"
engine=(third_party/qwen4_fast/qwen4_fast_iq --mode serve --model "$MODEL" --ple-gguf "$PLE"
        --dflash "$DFLASH" --max-seq 524544 --kv int8 --stop-ids 248044,248046)
"${engine[@]}" --no-prefix-cache < "$DIR/cold.req" > "$DIR/cold.log" 2>&1
"${engine[@]}" < "$DIR/reuse.req" > "$DIR/reuse.log" 2>&1
python3 tests/qwen4_prefix_cases.py "$TOKENIZER" "$DIR" --native "$DIR/cold.log" "$DIR/reuse.log"
```

La secuencia de reutilización es A, A, B, A para cada tamaño. El verificador comprueba el número de tokens, los contadores del motor, la igualdad de los IDs completos de salida y los folios en el orden solicitado.

## Qwen4 en la RTX 3090

### Ediciones en documentos de 120.000 y 500.000 tokens

El 12 de diciembre de 2026 se compararon dos compilaciones de Qwen4-35B-A3B-obliterated con los mismos pesos, KV INT8, DFlash2 Q4 y los 10.240 expertos en una sola RTX 3090. Con 500.000 tokens, corregir el folio LUNA cerca del final redujo el tiempo total un **89,3 %**. La corrección posterior del folio ROBLE, al 62 % del documento, ahorró un **47,3 %**. La primera consulta con el modelo cargado y sin prefijo reutilizable ahorró un **2,0 %**.

| Entrada | Posición editada | Reutilizados | Leídos | Total anterior | Total nuevo | Tiempo ahorrado |
|---|---:|---:|---:|---:|---:|---:|
| 120.000 | Sin caché | 0 | 120.000 | 17,49 s | 17,19 s | 1,75 % |
| 120.000 | 113.018 | 112.640 | 7.360 | 17,66 s | 1,88 s | 89,37 % |
| 120.000 | 75.025 | 63.488 | 56.512 | 17,72 s | 8,71 s | 50,86 % |
| 500.000 | Sin caché | 0 | 500.000 | 80,56 s | 78,93 s | 2,03 % |
| 500.000 | 469.978 | 468.992 | 31.008 | 80,49 s | 8,64 s | 89,26 % |
| 500.000 | 311.991 | 253.952 | 246.048 | 80,64 s | 42,48 s | 47,32 % |

Cada fila corresponde a una solicitud por versión en la misma sesión de pruebas. Las posiciones se cuentan desde cero. En cada tamaño se cambió un solo token por edición, manteniendo la corrección anterior y la pregunta original. El motor anterior leyó la entrada completa en los seis casos. El tiempo nativo incluye el envío de los IDs, la lectura y la recepción de los 146 o 1.024 tokens generados. A 500.000 tokens sin caché, la lectura pasó de 6.540 a 6.670 tokens/s y la generación de 256,6 a 264,5 tokens/s. La [segunda pasada de control](qwen4-3090-history.json) tardó 79,11 s con esa misma entrada sin caché. Las diferencias pequeñas pueden variar entre pasadas.

#### Qué se reutiliza

El [motor](../third_party/qwen4_fast/csrc/engine_iq.cu) conserva los tres estados más recientes y las filas de DFlash. El [planificador](../third_party/qwen4_fast/csrc/prefill_iq.hpp) guarda hasta cuatro estados anteriores al terminar lotes cerca del 50 %, 75 %, 87,5 % y 93,75 % del documento, desde 65.536 tokens. Compara los IDs del prefijo antes de restaurar un estado. Descarta los estados posteriores y vuelve a calcular todo el sufijo, incluida la ventana completa del borrador. Cambiar el inicio antes del primer estado exige leer el documento entero. La caché corresponde a la última solicitud del motor.

Los puntos adicionales ocuparon 251,8 MiB además de los 268,9 MiB de la caché reciente. El motor reduce la cantidad de estados si falta VRAM y respeta la reserva configurada. En la primera lectura nativa de 500.000 tokens quedaron al menos 461 MiB libres, con 100 % de uso mediano y 303,98 W de media. Durante la lectura del código por HTTP, la GPU indicó limitación por potencia en 141 de 141 muestras y ninguna limitación térmica. El límite siguió en 310 W.

Los cambios que también benefician a la primera consulta agrupan hasta 320 filas del [selector de atención](../third_party/qwen4_fast/csrc/qsa_rank.cuh), reducen las escrituras en memoria compartida de los [expertos](../third_party/qwen4_fast/csrc/kernels_iq_w4.cuh) y evitan conversiones intermedias conservando el redondeo BF16. La verificación de ocho tokens anticipa las cargas de pesos y activaciones. Se descartaron cuatro variantes de atención con discrepancias.

#### Comprobación del servicio

Coincidieron los **13.064 IDs de salida** de las 71 solicitudes nativas, incluidos los de parada. Las [65 de regresión](#repetir-las-65-solicitudes-de-la-última-pasada) reprodujeron 9.554 IDs y los contadores de caché. Las [seis de edición](#repetir-las-ediciones-de-documentos-largos) reprodujeron 3.510 IDs y los doce folios en orden por solicitud. Pasaron nueve pruebas de CUDA, dos de CPU con UBSan y 45 de Python. La comparación mide paridad con el motor anterior en estos casos. Las respuestas de pedidos de 500.000 tokens alcanzaron el límite de 1.024 tokens de salida.

| Solicitud HTTP | Reutilizados | Tiempo completo | Generación (tokens/s) |
|---|---:|---:|---:|
| 120.000 originales | 0 | 17,493 s | 233,7 |
| 120.000 con otra pregunta | 119.808 | 0,744 s | 230,4 |
| 120.000 con el folio LUNA corregido | 112.640 | 2,112 s | 225,9 |
| 120.000 con ambos cambios | 63.488 | 8,958 s | 228,9 |
| 500.000 originales | 0 | 80,778 s | 263,7 |
| 500.000 con otra pregunta | 499.712 | 3,749 s | 295,5 |
| 500.000 con el folio LUNA corregido | 468.992 | 9,767 s | 301,0 |
| 500.000 con ambos cambios | 253.952 | 43,828 s | 299,7 |
| 500.000 de código | 0 | 76,227 s | 310,8 |

Las veinte solicitudes HTTP devolvieron estado 200 y los doce folios en orden. Tras revertir las dos correcciones, el servicio reprodujo el texto original en ambos tamaños. El código sin caché tardó 76,23 s frente a 77,62 s de la pasada anterior. Las nueve repeticiones del código con caché tuvieron una mediana de 0,784 s y un intervalo de 0,774 a 0,818 s. Los tiempos HTTP incluyen tokenización y recepción de la respuesta. Los [datos por solicitud](qwen4-3090-history.json) identifican los binarios, las entradas y las salidas.

## Historial de mediciones de la RTX 3090

### Lectura y generación antes de ampliar la caché

El 12 de diciembre de 2026, la lectura de **500.000 tokens** de pedidos pasó de 6.022 a **6.573 tokens/s**. El motor tardó 76,07 s en leer la entrada y 80,14 s en completar la solicitud con 1.024 tokens de salida. La referencia es la [versión anterior con lotes de hasta seis bloques](#lotes-de-hasta-seis-bloques-y-optimización-de-cuda). Ambas utilizaron Qwen4-35B-A3B-obliterated, 524.544 posiciones, KV INT8, los 10.240 expertos en la GPU, DFlash2 Q4, búsqueda en la entrada y generación greedy.

| Entrada | Lectura anterior | Lectura nueva | Generación anterior (tokens/s) | Generación nueva (tokens/s) | Total anterior | Total nuevo |
|---|---:|---:|---:|---:|---:|---:|
| 120.000 A | 18,503 s | 16,788 s | 225,9 | 228,6 | 19,169 s | 17,449 s |
| 120.000 B | 0,063 s | 0,062 s | 221,2 | 224,2 | 0,742 s | 0,730 s |
| 500.000 A | 83,031 s | 76,068 s | 254,0 | 257,0 | 87,147 s | 80,138 s |
| 500.000 B | 0,086 s | 0,084 s | 284,0 | 287,1 | 3,785 s | 3,733 s |

A empieza con los pesos cargados y sin reutilizar prefijos. B pide los mismos doce folios en otro orden y reutiliza 119.808 o 499.712 tokens. Las dos preguntas B se repitieron además con caché vacía. La lectura incluye el primer ID de salida y el total nativo incluye la transferencia por entrada y salida estándar. Los [resultados completos](qwen4-3090-cuda.json) incluyen las huellas de ambos binarios, los conteos, los tiempos y las muestras de la GPU.

#### Cambios y controles numéricos

- El perfil CUPTI de la versión anterior atribuyó 25,25 s a los expertos y 10,00 s a la atención sobre 82,44 s de kernels fuera de los grafos CUDA. Las tablas de rendimiento se midieron con el perfilador desactivado.
- El [cálculo de expertos](../third_party/qwen4_fast/csrc/kernels_iq_w4.cuh) carga fragmentos completos con `ldmatrix` y usa productos enteros de 16 columnas cuando hay dos escalas. En la atención dispersa, cada grupo de hilos anticipa la lectura de claves y valores INT8 mientras procesa el grupo actual. Durante la generación, los [kernels de verificación](../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh) agrupan rutas del mismo experto en pares y dejan los casos individuales para el final. La combinación de las cuatro ramas de un token reutiliza lecturas cercanas.
- El [planificador](../third_party/qwen4_fast/csrc/prefill_iq.hpp) mantiene los bloques lógicos de 1.024 y el máximo físico de 6.144 filas. En el arranque, el [motor](../third_party/qwen4_fast/csrc/engine_iq.cu) compara las salidas completas de multiplicaciones FP16 con datos sintéticos frente al cálculo de 1.024 filas. En esta GPU coincidieron 14 de 14 combinaciones preseleccionadas de dimensiones y tamaño de lote. Cada combinación que falle conserva las multiplicaciones de 1.024 filas. Las multiplicaciones BF16 siguen usando su tamaño original.
- Pasaron las ocho pruebas CUDA, las dos pruebas C++ de CPU con UBSan y las 45 pruebas Python. Se compararon 48 combinaciones de tamaño, distribución de tokens y tipo de cuantización de los expertos. La [prueba de atención](../tests/qwen4_attention_test.cu) incluye las colas incompletas y los grupos enmascarados. Las de [lectura](../tests/qwen4_moe_prefill_test.cu) y [generación](../tests/qwen4_moe_pairs_test.cu) contrastan los productos con un cálculo escalar y con los kernels de un solo token, respectivamente.

#### Validación del servicio

En las [65 solicitudes nativas](#repetir-las-65-solicitudes-de-la-última-pasada) se reprodujeron los 9.554 IDs de salida, incluidos los tokens de parada, los contadores de caché y la aceptación media del borrador con la precisión registrada. Las 13 respuestas largas de pedidos coincidieron además con las referencias sin caché. Las sondas breves de recorte y edición se compararon con la pasada anterior. Las 14 respuestas HTTP devolvieron estado 200, el texto completo de referencia y los doce folios en orden.

| Entrada | Tokens reutilizados | HTTP anterior | HTTP nuevo |
|---|---:|---:|---:|
| 120.000 pedidos A | 0 | 19,511 s | 17,855 s |
| 120.000 pedidos B | 119.808 | 0,766 s | 0,760 s |
| 500.000 pedidos A | 0 | 88,503 s | 81,663 s |
| 500.000 pedidos B | 499.712 | 3,883 s | 3,835 s |
| 500.000 código | 0 | 84,629 s | 77,622 s |
| 500.000 código repetido | 499.712 | 0,833 s | 0,840 s |

El tiempo HTTP incluye la tokenización y la recepción de la respuesta completa. Las tablas muestran una ejecución por fila y versión. Al repetir el mismo código con caché nueve veces en la versión instalada, la mediana fue de **0,800 s**, con un intervalo observado de 0,763 a 0,840 s. La tabla recoge la primera repetición. La versión anterior solo tiene una medición de este caso. La igualdad de las salidas se comprobó en las entradas ensayadas.

En la lectura nativa de 500.000 A se midieron 100 % de utilización mediana, 306,29 W de media, 72,31 °C de máxima y al menos 716 MiB de VRAM libre. El límite de potencia siguió en 310 W. Durante la lectura HTTP del código sin caché, excluidos los tres segundos iniciales y los dos finales, el controlador informó limitación por potencia en 145 de 145 muestras y ninguna limitación térmica. El máximo absoluto de tokens por segundo sigue abierto.


### Lotes de hasta seis bloques y optimización de CUDA

El 12 de diciembre de 2026, Qwen4-35B-A3B-obliterated leyó **500.000 tokens en 83,03 s** y generó 1.024 tokens a **254 tokens/s**. El motor completó la solicitud en 87,15 s, un 8,6 % menos que en la [pasada de dos bloques](#procesamiento-de-dos-bloques-juntos). Se mantuvieron los pesos, los 10.240 expertos en VRAM, 524.544 posiciones, KV INT8, DFlash2 Q4, la búsqueda de secuencias en la entrada y la generación greedy con el vocabulario completo.

| Entrada | Lectura anterior (tokens/s) | Lectura nueva (tokens/s) | Generación anterior (tokens/s) | Generación nueva (tokens/s) | Total anterior | Total nuevo |
|---|---:|---:|---:|---:|---:|---:|
| 120.000 A | 5.990,7 | 6.485,4 | 217,2 | 225,9 | 20,723 s | 19,169 s |
| 120.000 B | 3.046,4 | 3.046,0 | 213,3 | 221,2 | 0,764 s | 0,742 s |
| 500.000 A | 5.495,7 | 6.021,8 | 238,5 | 254,0 | 95,365 s | 87,147 s |
| 500.000 B | 3.316,3 | 3.367,5 | 266,6 | 284,0 | 4,022 s | 3,785 s |

La pregunta A se envió con el modelo cargado y sin prefijo reutilizable. B cambió el orden de los folios solicitados. La tasa de lectura de B solo cuenta los 192 o 288 tokens que hubo que volver a evaluar. La lectura incluye el primer ID de salida y el total incluye la transferencia por entrada y salida estándar. Las dos preguntas B también se ejecutaron sin prefijo para comprobar los resultados.

#### Qué cambió en el motor

- El [planificador](../third_party/qwen4_fast/csrc/prefill_iq.hpp) agrupa hasta seis bloques de 1.024 filas en SM86 con KV INT8 y Gated DeltaNet en modo WY. Mantiene las dimensiones originales de las multiplicaciones de cuBLAS, los límites de caché, la transición a atención dispersa y las últimas 4.096 filas para el borrador. El registro de arranque en esta placa mostró `pf_chunk=1024` y `pf_batch=6144`.
- El [motor](../third_party/qwen4_fast/csrc/engine_iq.cu) reutiliza memoria temporal entre etapas consecutivas y separa los estados que deben sobrevivir hasta confirmar los tokens. Tras descontar los estados, los expertos y la reserva configurada, los umbrales de 896, 1.152 y 1.408 MiB permiten lotes de 2.048, 4.096 y 6.144 filas respectivamente. Por debajo de esos umbrales o al simular una tarjeta de menor capacidad conserva el bloque lógico.
- Los expertos leen ambas mitades de cada grupo de filas de forma contigua. Gated DeltaNet redondea de FP16 a BF16 durante la lectura de las proyecciones y evita escribir una copia completa en memoria. La atención dispersa calcula máximos parciales junto con las puntuaciones y omite grupos sin candidatos, conservando el desempate por posición. DFlash adelanta productos independientes y mantiene el orden de acumulación de la atención.
- En una prueba preliminar sin reutilización de prefijos, la lectura de 500.000 tokens tardó 88,49 s con 4.096 filas y 87,95 s con 6.144. La diferencia fue pequeña. Las [mediciones completas](qwen4-3090-kernels.json) distinguen este ensayo, los tiempos de kernels con datos sintéticos y los resultados del motor integrado.

#### Precisión y rendimiento del servicio

Coincidieron los **9.554 IDs de salida de 65 solicitudes** con la compilación anterior, incluidos los tokens de parada. También coincidieron las entradas, los contadores de caché y la aceptación media del borrador con la precisión publicada por el motor. Las 13 respuestas largas de pedidos reprodujeron los 8.922 IDs de las referencias sin caché y los doce folios en el orden pedido. Las dos sondas de recorte y edición a 500.000 se cotejaron con la pasada anterior. La paridad cubre las entradas y la GPU ensayadas.

Las seis solicitudes HTTP devolvieron estado 200, el mismo texto completo y los doce folios en orden. El tiempo incluye tokenización y recepción de la respuesta completa. Las dos consultas de pedidos de 500.000 generaron 1.024 tokens cada una. Las demás generaron 145.

| Solicitud | Tokens reutilizados | HTTP anterior | HTTP nuevo |
|---|---:|---:|---:|
| 120.000 pedidos A | 0 | 21,099 s | 19,511 s |
| 120.000 pedidos B | 119.808 | 0,794 s | 0,766 s |
| 500.000 pedidos A | 0 | 96,708 s | 88,503 s |
| 500.000 pedidos B | 499.712 | 4,149 s | 3,883 s |
| 500.000 código | 0 | 93,652 s | 84,629 s |
| 500.000 código repetido | 499.712 | 0,824 s | 0,833 s |

Con 500.000 tokens en frío, el tiempo HTTP bajó un 8,5 % en pedidos y un 9,6 % en código. Repetir el mismo código con caché tardó 9 ms más. Cada fila corresponde a una ejecución por versión, por lo que se desconoce si esa pequeña diferencia es reproducible.

Durante la lectura nativa de 500.000 A, la mediana de utilización fue del 100 %, con 308,71 W de media, 73,84 °C de máxima y un mínimo de 716 MiB de VRAM libre. En la consulta HTTP de código sin caché se descartaron los tres primeros segundos y los dos últimos. El controlador indicó limitación por potencia en 159 de 159 muestras y ninguna limitación térmica. Los 310 W limitan la frecuencia de esta tarjeta. El máximo posible de tokens por segundo sigue abierto.

### Procesamiento de dos bloques juntos

El 12 de diciembre de 2026 se probaron dos preguntas sobre los mismos pedidos con 120.000 y 500.000 tokens de entrada. La pregunta A parte de una caché vacía. B cambia el orden de los folios solicitados. Las mediciones corresponden a Qwen4-35B-A3B-obliterated, KV INT8, 524.544 posiciones y DFlash2 Q4. Los 10.240 expertos permanecieron en la GPU. Se mantuvieron los pesos, la selección de atención, el vocabulario y el criterio de generación greedy.

| Solicitud | Lectura anterior | Lectura nueva | Generación anterior (tokens/s) | Generación nueva (tokens/s) | Tiempo total anterior | Tiempo total nuevo |
|---|---:|---:|---:|---:|---:|---:|
| 120.000 A | 23,189 s | 20,031 s | 216,6 | 217,2 | 23,881 s | 20,723 s |
| 120.000 B | 71 ms | 63 ms | 212,8 | 213,3 | 0,774 s | 0,764 s |
| 500.000 A | 105,860 s | 90,980 s | 238,1 | 238,5 | 110,245 s | 95,365 s |
| 500.000 B | 98 ms | 87 ms | 266,2 | 266,6 | 4,064 s | 4,022 s |

La lectura incluye el primer ID generado. El total del motor incluye la transferencia por entrada y salida estándar. La carga inicial de 500.000 pasó de 4.723 a 5.496 tokens/s. La generación se mantuvo prácticamente igual. B reutilizó 119.808 o 499.712 tokens según el tamaño. A 500.000 el ahorro al responder B es pequeño porque, tras restaurar la caché, solo se evalúan 288 tokens y se generan 1.024.

#### Cómo se conservó la precisión

En una entrada de 16.384 tokens, ampliar también las multiplicaciones de cuBLAS a 2.048 filas cambió las 172 huellas de estados internos comparadas. El primer cambio apareció en la primera capa al terminar el primer bloque. Al mantener las multiplicaciones BF16 en 1.024 filas, las 172 huellas coincidieron. La versión de dos bloques conservó esa dimensión tanto en FP16 como en BF16. Cada matriz de pesos se descomprime una sola vez para dos bloques consecutivos.

Esa versión permitía lotes de 2.048 filas en SM86 con KV INT8, bloques lógicos de 1.024, Gated DeltaNet con WY y memoria suficiente. Tras reservar los estados, los expertos y el margen configurado, requería 1.280 MiB disponibles para el área temporal, los grafos CUDA y los puntos de recuperación. Con menos espacio o una simulación de capacidad mantiene el lote de 1.024. También procesa por separado los bloques que cruzarían el cambio entre atención densa y dispersa o tocarían la ventana final de DFlash y la caché.

El área de resultados parciales de los expertos se reutiliza en etapas consecutivas de PLE, Gated DeltaNet y atención. Esto ahorra 192 MiB con lotes de 2.048 frente a reservar cada matriz por separado. El estado de PLE necesario para confirmar tokens especulativos permanece en una región independiente. También se redujeron las lecturas de atención dispersa, los conflictos de bancos de memoria compartida y el trabajo de los expertos con grupos incompletos. Las [mediciones de GPU](qwen4-3090-batches.json) distinguen los ensayos sintéticos de las solicitudes completas.

#### Validación de las salidas

En las 55 solicitudes de la pasada anterior coincidieron los 8.305 IDs de salida, los contadores de caché y la aceptación media con la precisión que informa el motor. Las dos sondas breves de recorte y edición se compararon con esa pasada. Esas dos sondas siguen sin referencia independiente en frío.

Se agregaron diez solicitudes para llegar a 65. Se amplió una conversación hasta 12.287 tokens a partir de dos posiciones de caché, 1.024 y 3.072. Ambas ampliaciones dieron los mismos 24 IDs que la lectura completa. Se forzó además una lectura completa de las dos preguntas B, con tiempos totales de 21,17 s a 120.000 y 95,49 s a 500.000. Sus respuestas coincidieron con las obtenidas al reutilizar A. Las trece respuestas largas completas reprodujeron los 8.922 IDs esperados y recuperaron los doce folios en orden.

El [test del plan de lectura](../tests/qwen4_prefill_test.cpp) verifica el espacio disponible, los límites de atención y los puntos de recuperación. Las pruebas CUDA comparan [puntuaciones e índices](../tests/qwen4_qsa_test.cu) con CPU y comprueban [69.632 combinaciones de signos y magnitudes](../tests/qwen4_moe_test.cu) de las tablas IQ2 e IQ3. Las [instrucciones de reproducción](#repetir-las-comprobaciones) incluyen el caso de ampliación.

#### Servicio con lotes de dos bloques

Las seis respuestas HTTP verificadas devolvieron estado 200, reprodujeron el texto de referencia completo y recuperaron los doce folios en el orden solicitado. El tiempo abarca la petición completa, incluida la tokenización. El cliente de medición se interrumpió durante el primer intento con código. Se excluyó esa solicitud y se envió una consulta breve sin relación para invalidar la caché antes de repetir la medición. Las dos consultas de pedidos de 500.000 generaron 1.024 tokens cada una. Las otras cuatro generaron 145.

| Solicitud | Tokens reutilizados | HTTP anterior | HTTP actual |
|---|---:|---:|---:|
| 120.000 pedidos A | 0 | 24,22 s | 21,10 s |
| 120.000 pedidos B | 119.808 | 0,80 s | 0,79 s |
| 500.000 pedidos A | 0 | 111,54 s | 96,71 s |
| 500.000 pedidos B | 499.712 | 4,13 s | 4,15 s |
| 500.000 código | 0 | 110,68 s | 93,65 s |
| 500.000 código repetido | 499.712 | 0,87 s | 0,82 s |

En la consulta de pedidos de 500.000 tokens en frío, el tiempo HTTP se redujo un 13,3 %. Al cambiar la pregunta con caché, el tiempo aumentó 16 ms (0,4 %). Esta medición aislada no permite concluir que la latencia con caché haya cambiado de manera sostenida.

#### Potencia y alcance

En la lectura nativa de 500.000 A, la GPU registró una mediana de utilización del 100 %, 309,19 W de media, 74,09 °C como máximo y al menos 860 MiB de VRAM libre. El límite de potencia se mantuvo en 310 W. En la solicitud HTTP de código, tras omitir tres segundos al inicio y dos al final, el controlador indicó limitación por potencia en 176 de 176 muestras y ninguna limitación térmica. Todavía se puede reducir trabajo por token. Estos datos miden el límite eléctrico durante la prueba y no permiten deducir un máximo absoluto de tokens por segundo.

Cada fila representa una ejecución. Variaciones pequeñas pueden deberse a la carga del escritorio, la frecuencia o la temperatura. La igualdad de los IDs se comprobó en las entradas ensayadas en esta RTX 3090.

## Mediciones de la primera optimización de CUDA

Medición del 12 de diciembre de 2026. La versión anterior del servidor usaba Qwen4-35B-A3B-obliterated, KV INT8, 524.544 posiciones, bloques de entrada de 1.024 tokens, DFlash2 Q4 y búsqueda de secuencias en el prompt. Se mantuvieron los pesos, los 10.240 expertos en VRAM, el vocabulario completo y la generación greedy. Los [datos de las pasadas](qwen4-3090-gpu.json) incluyen las huellas de los binarios y de los IDs, los tiempos y las muestras de la GPU. La referencia es la compilación que ya tenía un punto de recuperación.

### Rendimiento del motor

Se usaron los mismos IDs de entrada y el mismo orden de solicitudes en las tres pasadas. A recibe la entrada completa. B cambia el orden de los doce folios solicitados y comparte 119.940 o 499.901 tokens con A. La lectura incluye el primer ID generado. El tiempo completo incluye también la transferencia por la entrada y salida estándar del proceso.

| Entrada | Versión | Lectura | Generación (tokens/s) | Tiempo completo |
|---|---|---:|---:|---:|
| 120.000 A | Referencia | 27,263 s | 203,7 | 28,000 s |
| 120.000 A | Primera pasada | 23,197 s | 209,3 | 23,914 s |
| 120.000 A | Segunda pasada | 23,189 s | 216,6 | 23,881 s |
| 120.000 B | Referencia | 565 ms | 199,8 | 1,321 s |
| 120.000 B | Segunda pasada | 71 ms | 212,8 | 0,774 s |
| 500.000 A | Referencia | 124,600 s | 215,2 | 129,472 s |
| 500.000 A | Primera pasada | 106,766 s | 229,8 | 111,306 s |
| 500.000 A | Segunda pasada | 105,860 s | 238,1 | 110,245 s |
| 500.000 B | Referencia | 671 ms | 240,1 | 5,023 s |
| 500.000 B | Segunda pasada | 98 ms | 266,2 | 4,064 s |

En frío, el motor pasó de 4.013 a 4.723 tokens de entrada por segundo a 500.000. La primera pasada cambió la disposición de los datos en memoria compartida para los expertos, las lecturas de matrices de atención y el cálculo de posiciones RoPE. También eliminó copias durante la verificación GDN y aplicó el mismo redondeo BF16 en el consumidor de las proyecciones de mezcla. La segunda pasada agrupó lecturas de los expertos durante la generación y compactó los índices de los histogramas de atención en registros. La reducción adicional del tiempo de lectura fue del 0,85 %. Se trata de mediciones individuales, sensibles a la temperatura y a la carga del escritorio.

Con bloques de 2.048 tokens, la lectura de 500.000 tardó 115,242 s en la compilación de prueba instrumentada. Las dos salidas de 500.000 cambiaron desde el primer ID, aunque las de 120.000 coincidían. Se descartó esa configuración. Los ensayos con kernels aislados utilizaron datos sintéticos y sirvieron para escoger candidatos. Las cifras de la tabla proceden del motor con solicitudes reales y sin el perfilador.

### Servicio tras la segunda pasada

Las seis respuestas HTTP devolvieron estado 200, coincidieron íntegramente con los textos de referencia y recuperaron los doce folios en orden. Las mediciones incluyen renderizado, tokenización, inferencia y devolución del texto completo. Las respuestas de pedidos de 500.000 tokens contienen 1.024 tokens de salida y las demás contienen 145.

| Solicitud | Tokens reutilizados | HTTP anterior | HTTP de la segunda pasada | Menos tiempo |
|---|---:|---:|---:|---:|
| 120.000 pedidos A | 0 | 28,33 s | 24,22 s | 14,5 % |
| 120.000 pedidos B | 119.808 | 1,53 s | 0,80 s | 47,7 % |
| 500.000 pedidos A | 0 | 130,77 s | 111,54 s | 14,7 % |
| 500.000 pedidos B | 499.712 | 5,84 s | 4,13 s | 29,2 % |
| 500.000 código | 0 | 130,28 s | 110,68 s | 15,0 % |
| 500.000 código repetido | 499.712 | 2,75 s | 0,87 s | 68,5 % |

### Precisión y recuperación del contexto

Las once respuestas largas completas reprodujeron los **7.752 IDs de referencia**, incluidos los tokens de parada del motor. Las once recuperaron los doce folios en el orden solicitado. La secuencia total tuvo 55 solicitudes. En 50 se compararon los IDs y la aceptación media con la primera pasada y en otras tres se contrastaron los IDs con la referencia en frío. Dos entradas auxiliares, un recorte y una edición de un solo ID, ejercitaron cambios de estado. Se verificó la respuesta completa al volver a la pregunta de referencia. Esas dos salidas auxiliares breves carecen de referencia independiente en frío.

El motor conserva los estados de tres límites de bloque consecutivos y 4.096 filas BF16 de entrada al borrador. Al recibir otra solicitud compara los IDs y restaura el último estado válido. Vuelve a proyectar las filas que pertenecen a la ventana de 2.048 tokens de la **nueva** entrada. Con 500.000 tokens, B reutilizó 499.712 y procesó 288. Al recortar la entrada hasta 499.712, el motor restauró 498.688. Al cambiar el ID en la posición 498.687, contando desde cero, restauró 497.664. Cuando no coincide ningún estado, procesa el prompt completo.

Los tres estados y las filas del borrador ocuparon 268,9 MiB. Si falta memoria por encima de la reserva, el motor intenta guardar un solo estado de unos 63 MiB y después puede funcionar sin reutilización. El servidor Python también conserva un prefijo del texto renderizado y sus IDs para el BPE compatible, únicamente en límites de línea que separan los segmentos del tokenizador. Un cambio de tokenizador no reconocido desactiva esa optimización. La opción `--no-prefix-cache` desactiva ambas cachés. El estado se comparte dentro de cada proceso y se pierde al reiniciar.

### Uso de la GPU y alcance

Durante la lectura fría final de 500.000, 209 muestras tomadas cada medio segundo dieron una mediana de utilización del 100 %, una potencia media de 309,46 W sobre los 310 W configurados, una frecuencia mediana de 1.575 MHz y un máximo de 74,91 °C. Quedaron al menos 1.167 MiB de VRAM libre en ese intervalo. La referencia también consumía unos 309 W. La mejora se obtuvo reduciendo trabajo y tráfico de memoria con el mismo presupuesto de potencia.

En la solicitud HTTP de código con 500.000 tokens se registraron los motivos de limitación de frecuencia con `nvidia-smi`. Se descartaron los tres segundos iniciales y los dos finales. El controlador marcó el límite de potencia en 210 de 210 muestras. El contador de potencia y el reloj de muestreo registraron unos 105 s cada uno. Sus lecturas difieren en 45 ms, menos de un intervalo de muestreo. Ambos contadores de limitación térmica se mantuvieron sin cambios.

Por separado, una copia de 192 MiB con lectura y escritura y dos multiplicaciones cuadradas de tamaño 4.096 dieron medianas de 840 GB/s, 128,6 TFLOP/s en BF16 y 230,7 TOP/s en INT8. Cada medición agrupó 24 operaciones en once rondas. Esas cargas miden capacidades distintas de la tarjeta. La potencia observada establece el límite eléctrico de esta configuración. El rendimiento máximo posible del modelo sigue abierto. La paridad cubre las entradas medidas en esta GPU y no certifica todas las posibles conversaciones.

### Repetir las comprobaciones

El [generador de solicitudes](../tests/qwen4_prefix_cases.py) produce también `ring.req` y `resume.req`. Tras los dos ensayos de [prefijos compartidos](#qwen4-prefijos-compartidos), con la tarjeta libre de otros motores y el mismo arreglo de argumentos, se pueden ejecutar las secuencias de recorte, edición y ampliación. La comprobación requiere los tres puntos de recuperación y bloques de 1.024.

```bash
"${engine[@]}" < "$DIR/ring.req" > "$DIR/ring.log" 2>&1
"${engine[@]}" < "$DIR/resume.req" > "$DIR/resume.log" 2>&1
python3 tests/qwen4_prefix_cases.py "$TOKENIZER" "$DIR" \
    --native "$DIR/cold.log" "$DIR/reuse.log" --ring "$DIR/ring.log" --resume "$DIR/resume.log"
```

Las pruebas [de memoria y ventanas](../tests/qwen4_prefill_test.cpp) y [del selector CUDA](../tests/qwen4_qsa_test.cu) cubren alineaciones, reducción de contexto, empates, ceros, colas parciales y cambios de algoritmo junto a los umbrales de filas y columnas.

#### Repetir las ediciones de documentos largos

Con el servicio detenido y la GPU libre, ejecutar en serie las dos pruebas. La segunda necesita memoria para los cuatro puntos de recuperación adicionales. El generador escribe también los cuerpos HTTP de cada edición. En cada longitud se pide primero el documento original, luego se cambia un dígito de LUNA y finalmente se cambia uno de ROBLE manteniendo el de LUNA. El verificador compara los IDs completos con la ejecución sin caché, comprueba los contadores y exige los doce folios en orden.

```bash
"${engine[@]}" --no-prefix-cache < "$DIR/history.req" > "$DIR/history-cold.log" 2>&1
"${engine[@]}" < "$DIR/history.req" > "$DIR/history-cached.log" 2>&1
python3 tests/qwen4_prefix_cases.py "$TOKENIZER" "$DIR" \
    --history "$DIR/history-cold.log" "$DIR/history-cached.log"
```

#### Repetir las 65 solicitudes de la última pasada

El [verificador](../tests/qwen4_replay.py) usa las entradas generadas con `qwen4_prefix_cases.py` y la secuencia de [referencia](qwen4-3090-kernels.json). Las huellas y los contadores de la referencia proceden de la versión de dos bloques. Se necesita el mismo perfil del motor descrito en [prefijos compartidos](#qwen4-prefijos-compartidos), los tres puntos de recuperación y una GPU libre. El proceso se inicia una vez para toda la secuencia.

```bash
python3 tests/qwen4_replay.py "$DIR" > "$DIR/regression.req"
"${engine[@]}" < "$DIR/regression.req" > "$DIR/regression.log" 2>&1
python3 tests/qwen4_replay.py "$DIR" --check "$DIR/regression.log"
```

Los nueve ejecutables CUDA usan entradas sintéticas. Las pruebas de [DFlash](../tests/qwen4_df_attn_test.cu) cubren el borde de la ventana causal y las de [Gated DeltaNet](../tests/qwen4_gdn_test.cu) comparan las proyecciones, la convolución, su historial y la conversión de la salida de la compuerta. La [verificación de ocho tokens](../tests/qwen4_s8tc_verify_test.cu) compara los productos de seis formatos de pesos y cinco dimensiones con la ruta de referencia.

```bash
for kernel in qsa attention df_attn moe moe_pairs moe_prefill ple gdn s8tc_verify lmhead_mask; do
    nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 "tests/qwen4_${kernel}_test.cu" -o "$DIR/$kernel" || exit 1
    "$DIR/$kernel" || exit 1
done
```

### Streaming SSE, KV-Head Shield, ban CJK nativo, sampling y `--ple-io mmap` (2026-12-13)

Se implementaron cinco mejoras en `engine_iq.cu`, los kernels LM-head/PLE, `serve/qwen4_runtime.py` y `serve/qwen4_fast_server.py`, todas verificadas en RTX 3090 con `--max-seq 524544 --kv int8`:

- **Paridad y pruebas unitarias**: 10/10 tests CUDA (`lmhead_mask` añadido en [la prueba de máscara y PLE](../tests/qwen4_lmhead_mask_test.cu)), 2/2 suites CPU con ASan/UBSan (`tests/qwen4_request_test.cpp`, `tests/qwen4_prefill_test.cpp`), 54/54 pruebas Python (`serve.test_qwen4_fast_server`, `serve.test_qwen4_protocol`), paridad `hybrid-both` 64/64 (`0-DIFF PASS`, `274.8 tok/s` vs `159.5 tok/s` nospec, `avg_accept=3.300`) y `0-diff` exacto en corto y 16K frente al binario previo.
- **SSE incremental y cancelación nativa (`SREQ`/`PRG`/`TOK`/`END`/`CANCEL`)**: en el servidor vivo `:18000` entregó 212 chunks incrementales desde `0.045 s` hasta `2.405 s` sin `U+FFFD`, validó `tool_calls` (`bash` `pwd`) en `stream: false` y `stream: true`, y `CANCEL` abortó prefill a mitad de ejecución en `230.6 ms` con recuperación limpia en la siguiente solicitud.
- **KV-Head Shield (`--prefix-cache-min-tokens 4096`)**: protegió un caché de 120K (`120.000` tokens, prefill `16.714 s`) frente a un probe no relacionado de 500 tokens (`shield=2048`, `95.6 ms` de prefill); la continuación 120K (`119.895` tokens) reutilizó `cached=119808` en `46.961 ms` (`248.0 tok/s`) con salida `0-diff` respecto a la corrida directa sin probe.
- **Ban CJK nativo en GPU + sampling determinista por semilla**: mapa de bits de 31 KiB con `3247/15520` tiles 100% CJK (`0xFFFF`) omitidos en `k_lmhead_packed_argmax`, `k_df_lmhead_topk16_stage1_packed` y `k_lmhead_packed_logits1` (`0` caracteres CJK fugados, `+3.63%` de `198.2` a `205.4 tok/s`). El sampler CPU exacto (`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `presence_penalty`, `seed`) alcanzó `139.9 tok/s` con reproducibilidad bit-exacta por semilla (`seed=42` HTTP y CLI).
- **A/B `--ple-io uva` vs `--ple-io mmap` (16K y 120K)**: paridad `0-diff` exacta en todos los casos. Con `mmap`, el arranque bajó de `26.02 s` a `11.96 s` y el `VmRSS` del proceso de `12.42 GB` (`12.44 GB` tras inferencia) a `1.18 GB` (`1.33 GB` tras inferencia, ahorro de `~10.6 GiB` de RAM y `VmSwap=0`), manteniendo el prefill cercano (`2.45 s` vs `2.35 s` en 16K; `15.04 s` vs `14.91 s` en 120K), pero el decode cayó `34%–42%` (`122.8` vs `212.0 tok/s` en 16K; `114.1` vs `173.6 tok/s` en 120K warm). Por ello `qwen4-fast.service` conserva `--ple-io uva` por defecto junto a `--prefix-cache-min-tokens 4096`, dejando `--ple-io mmap` disponible como opción de baja memoria.
