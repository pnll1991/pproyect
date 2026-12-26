# Verificación de Pi y Qwen4 en RTX 3090

El experimento deja las tres opciones desactivadas por defecto y no modifica el servicio en uso. La [guía de ejecución](../../rtx3090/README.md) describe el hardware, los casos, las comparaciones, los límites y la reversión. El [contrato del motor](../../../third_party/qwen4_fast/DRAFT_BRIDGE.md) define qué se cuenta como copia aceptada y qué se atribuye al borrador neuronal.

## Comprobaciones locales

Los [resultados de CPU](cpu-tests.txt) incluyen 23 pruebas de Node, las pruebas de admisión, prefill y DraftBridge en C++, las cuatro combinaciones de la extensión de Pi y el arranque de la CLI y el catálogo HTTP aislado. La selección del modelo y la carga de la extensión se comprobaron sin leer sesiones de usuario. La rama sintética conservó la prosa y permitió recuperar los argumentos y resultados tras tres llamadas reales a `session.compact()`. Al cambiar de sesión o rama se invalidaron las referencias. Una compactación manual fallida conservó la anterior. El control de transporte de pruebas usa una respuesta prefijada y se excluye de la evaluación de calidad.

### Prefijo en el SDK instalado

El [registro por turno](prefix-sdk.jsonl) proviene de cuatro sesiones de Pi 1.12.0 en memoria con los mismos once turnos sintéticos. La columna compartida mide la coincidencia exacta de tokens con el turno anterior, con cero al inicio. Cuanta más coincidencia, mayor es la oportunidad de reutilización. Las cifras pueden variar en unos pocos tokens al repetir por las referencias aleatorias de cada sesión.

| Configuración | Entrada acumulada | Compartida | Fuera del prefijo | Lecturas comprobadas |
| --- | ---: | ---: | ---: | ---: |
| Original | 226.658 | 198.743 | 27.915 | 0 |
| Solo agrupación | 226.658 | 198.743 | 27.915 | 0 |
| Compactación inmediata | 155.482 | 112.062 | 43.420 | 55 |
| Compactación agrupada | 181.845 | 149.719 | 32.126 | 35 |

Se verificaron 90 lecturas con texto exacto y llamada de origen, incluidas referencias que reaparecen en varios turnos. Agrupar redujo las posiciones fuera del prefijo un 26,0 % frente al recorte inmediato. Todavía quedaron 4.211 más que con el historial completo. La opción de agrupación sola conservó las once entradas idénticas. La posición de los recortes importa tanto como el tamaño del historial. Estas cifras describen el texto enviado. Solo el contador `cached` del motor permite saber cuántas posiciones restauró la GPU.

## Medición en la RTX 3090

La base usa el mismo ejecutable experimental con los tres cambios desactivados. La ejecución aparte del [binario instalado](control.jsonl) confirmó las mismas salidas de TypeScript simple, TypeScript múltiple y aritmética. Los [datos crudos](native.jsonl) incluyen calentamiento, solicitudes e IDs de salida. Las [tablas completas](tablas.md) cubren los resultados por tarea y variante. Los originales corresponden al commit local `a06e3df`.

La 3090 corrió Heretic v3 GSQ IQ3_XXS con DFlash2 Q4, KV INT8, PLE UVA, todos los expertos en VRAM, ventana de 122.880, bloques de 2048 tokens y sin razonamiento. El motor arrancó en 25,34 s. Se excluyeron la carga y los calentamientos de las medianas de tres repeticiones. Los tiempos incluyen todos los turnos y las recuperaciones solicitadas. Las repeticiones alternan el orden de las variantes. Son pruebas deterministas y acotadas a estos ejemplos, sin estimación de significancia estadística.

### Copia a partir del borrador neuronal

| Edición | Base | DraftBridge | Cambio de tiempo | Filas verificadas | Tokens copiados por puente |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust, una declaración | 883 ms | 639 ms | −27,6 % | 1040 → 680 | 48 |
| TypeScript, seis declaraciones | 1273 ms | 1213 ms | −4,7 % | 1448 → 1384 | 74 |
| TypeScript, una declaración | 550 ms | 559 ms | +1,7 % | 592 → 608 | 33 |

El mayor beneficio apareció donde el objetivo pudo verificar menos filas. Hubo cinco rechazos parciales por repetición en la edición múltiple, con la misma secuencia de salida. En la edición simple de TypeScript, parte de la copia sustituyó trabajo que ya hacía la búsqueda ordinaria. El control aritmético no consiguió ninguna copia útil. En los once turnos con contexto completo, nueve búsquedas con coincidencia fueron rechazadas sin aceptar copia y el tiempo de la secuencia subió de 6,84 a 6,94 s. No se debe extrapolar un porcentaje de edición a toda una sesión.

### Once turnos largos con resultados de herramientas

| Estrategia | Restaurados | Evaluados | Tiempo completo | Primer token mediano por turno |
| --- | ---: | ---: | ---: | ---: |
| Sin cambios | 188.416 | 38.242 | 6,84 s | 443 ms |
| Agrupar sin recortes solicitados | 188.416 | 38.242 | 6,87 s | 450 ms |
| Recorte sintético inmediato | 61.440 | 94.451 | 15,22 s | 679 ms |
| Mismo recorte en lotes | 118.784 | 62.833 | 10,62 s | 476 ms |
| Compactación transparente inmediata | 71.680 | 83.745 | 13,50 s | 650 ms |
| Compactación transparente en lotes | 118.784 | 63.019 | 10,65 s | 503 ms |
| Las tres opciones | 118.784 | 63.019 | 10,86 s | 533 ms |

Cuando el agente ya trunca resultados viejos, agruparlos en dos lotes de cinco redujo 30,2 % el tiempo del recorte sintético inmediato, y 21,2 % el de la compactación transparente inmediata. Con el historial completo, la agrupación no tuvo recortes que diferir y dejó intacta la entrada. Las tres opciones juntas tardaron 58,7 % más que la base. Aunque la entrada acumulada bajó, las posiciones efectivamente evaluadas subieron de 38.242 a 63.019. Editar resultados antiguos puede invalidar instantáneas del motor.

Las sondas A-B-A usaron 10.516 tokens en A. Con B de 4095 tokens se protegió la caché y se restauraron 10.240 tokens al volver a A. Con 4096 y 4097 no se restauraron posiciones. Esta protección ya existía. La salida de A se mantuvo idéntica, pero falló el criterio textual estricto por incluir negrita en `**OAK**`. Se mantiene ese fallo en las tablas.

### Exactitud y compactación de Pi

En 579 solicitudes del banco nativo, 84 pares con y sin DraftBridge y otros 78 pares con las dos opciones de contexto reprodujeron todos los IDs y la terminación. Paridad con la base no garantiza acierto. El pico muestreado fue de 17.940 MiB en el motor y 19.930 MiB en la placa, incluido el escritorio. Se recuperaron los resultados pedidos en las pruebas de omisión de un informe y de tres. Si el informe nunca había existido, las seis variantes intentaron pedir una lectura no declarada en lugar de responder `MISSING`. El banco rechazó la llamada sin ejecutar nada.

La comparación con el SDK de Pi incluyó 33 solicitudes en 18 trayectorias. La respuesta exigida era exactamente `LARCH/VIOLET/W37061`. El control completo acertó 6/6. Tanto el resumen habitual como la compactación transparente obtuvieron 0/6 con el criterio estricto. Hay diferencias prácticas que el puntaje único no muestra.

- Tras un corte, la herramienta permitió recuperar 3/3 fuentes al auditarlas. El modelo nunca la pidió. Devolvió un recibo inventado una vez y marcó el valor como ausente dos veces.
- Tras tres cortes, se verificaron las 9/9 fuentes conservadas y el modelo solicitó la correcta 3/3 veces. En las tres respuestas estaban los tres valores, pero también etiquetas adicionales. El resumen nativo perdió el recibo en los tres intentos. La conversación completa requirió 0,60 s, el resumen 4,08 s y el checkpoint literal con recuperación 0,72 s.
- La auditoría de integridad fue posterior a cada consulta. La conservación fiel de los datos y su uso correcto por el modelo son dos resultados distintos.

En la edición tras siete informes, la base y el puente solos acertaron 3/3. Las tres variantes con compactación fallaron en la última respuesta 3/3 cada una. En vez de editar, el modelo intentó leer otra vez el informe 7, que seguía visible. El primer token del objetivo ya era el inicio de una llamada antes de proponer con DFlash2. Hubo 27 tokens aceptados por la copia ordinaria y cero por el puente. La falla se conservó como tal, sin atribuir una mejora de tiempo a una respuesta incorrecta.

### Prueba de punta a punta

Con [Pi sin opciones](pi-base.json) se obtuvieron tres respuestas exactas. Con [las tres opciones](pi-all.json) hubo dos aciertos de tres. La primera respuesta sobre la región tuvo nueve tokens frente a los tres de la base y no coincidió con el texto esperado. El registro de RPC conserva solo el hash y la longitud, así que no permite determinar si cambió el significado o solo el formato. La repetición y la edición sí acertaron en ambos modos. Hubo cero reintentos de Pi y se restauraron 10.240 tokens en cada uno de los dos turnos posteriores.

Con el modelo caliente, la edición requirió 795 ms en la base y 831 ms con todo. El primer texto visible llegó en 251 y 831 ms respectivamente. Con la recuperación declarada, el adaptador valida las llamadas antes de mostrar la respuesta. Su tiempo visible incluye la generación completa. La primera consulta incluyó también la carga del modelo. Son dos recorridos individuales de validación de la integración. Ninguno fuerza el recorte de herramientas.

La [bitácora](queue.jsonl) acredita que el control, la comparación y las dos pruebas RPC corrieron en serie. La ejecución esperó unos 15 minutos con la cola ya armada hasta que el equipo quedó libre. El proceso experimental cerró antes de pasar a cada etapa siguiente. No se desplegaron cambios.

### Diagnóstico independiente de la edición tras siete informes

El [experimento adicional](../../rtx3090/followup.mjs) separó el efecto de omitir cinco informes del efecto de declarar la herramienta de recuperación. Se ejecutó después de congelar las tablas originales, sin cambiar las pruebas, recompilar el motor ni activar el puente. Para reproducirlo con el equipo libre y las comprobaciones de la [guía](../../rtx3090/README.md), usá un archivo de salida nuevo.

```sh
node bench/rtx3090/followup.mjs --gpu --out build/followup-nuevo.jsonl
```

Se repitió únicamente la última solicitud de TypeScript y se cambió la edición final por la de Rust para comprobar si el comportamiento se repetía. Ambas podían resolverse con el último mensaje. El modelo estaba cargado, con caché vacía al iniciar cada combinación. Los hashes de entrada y las secuencias completas de salida de TypeScript coincidieron con las tres repeticiones de `base` y de `transparent` del banco original en sus respectivas condiciones, incluso sin reutilización de prefijo.

| Informes visibles | Recuperación ofrecida | Exactas de entrada | Exactas al terminar | TypeScript | Rust |
| --- | --- | ---: | ---: | ---: | ---: |
| Siete | No | 2/2 | 2/2 | 4,66 s | 4,29 s |
| Siete | Sí | 0/2 | 2/2 | 6,71 s | 4,58 s |
| Dos | No | 2/2 | 2/2 | 3,65 s | 3,32 s |
| Dos | Sí | 0/2 | 1/2 | 3,91 s | 4,49 s |

Los [registros](followup.jsonl) incluyen los doce pases. Al ofrecer la recuperación, el modelo intentó usar funciones históricas o no declaradas en los cuatro primeros intentos. El analizador del adaptador pidió un único reintento en cada caso. Se conservó el prefijo y se agregó la instrucción habitual de corrección. Ninguna llamada llegó a ejecutarse. En el último caso de Rust, la segunda salida contenía el código exacto precedido por una línea ajena de un informe. Se mantiene como fallo.

El factor común fue presentar la herramienta junto con la plantilla que la describe, incluso con los siete informes completos. Esta prueba no separa ambos efectos ni predice el comportamiento de otras herramientas. Los tiempos incluyen los reintentos y cubren una ejecución por celda y lenguaje, sin los turnos anteriores. Son datos de diagnóstico, insuficientes para recomendar una política automática. Omitir sin dar acceso a la fuente solo se ensayó como control.

## Uso recomendado en pproyect

- **Edición literal de código.** Probar solo `--draft-bridge` cuando hay bloques largos que vuelven a coincidir con el original tras un cambio. Medir las filas verificadas y el tiempo del trabajo completo. Dejarlo apagado en ediciones breves sin beneficio probado.
- **Historial largo.** Conservarlo completo mientras quepa. Si ya se recortan resultados antiguos, usar `--stable-history` para agrupar esos cambios. La opción por sí sola no inicia recortes ni modifica la expulsión de caché.
- **Recuperación.** Reservar `--transparent-compact` para cuando haga falta compactar y se pueda comprobar la fuente. Si el resultado debe ser código exacto, preparar una llamada de edición sin herramientas con los datos necesarios ya presentes. Mantener acceso a las referencias en la sesión que recupera la evidencia. Esa separación es una recomendación de uso, no se implementó un selector automático.

La ejecución original y el diagnóstico finalizaron dentro de la hora prevista, incluida la espera de la GPU. Las opciones quedan desactivadas por defecto.
