# Contexto experimental para Pi

Extensión local para Pi 1.12.0. Las dos opciones son independientes y arrancan apagadas. No modifica el servidor, el motor, la configuración global ni las sesiones existentes.

## Prueba aislada

Desde la raíz de `pproyect`, con Node y Pi ya instalados, ejecutá estas pruebas sin GPU, proveedores ni conversaciones reales.

```sh
node --test serve/pi_context/policy.test.mjs
node serve/pi_context/check-pi.mjs "$(command -v pi)"
```

La segunda prueba usa un directorio temporal, sin configuración personal. Comprueba las cuatro combinaciones de flags en la CLI RPC, usa el SDK instalado para hacer tres compactaciones, recupera resultados y argumentos, fuerza un fallo y cambia de rama y de sesión. También ejercita la compactación estándar con una respuesta sintética. No mide la calidad de un modelo.

Para cargar la extensión solo en una invocación y comprobar el estado sin pedir inferencia, usá esta shell aislada. Quitá cualquiera de los dos flags para probar el otro. Al salir se borra el directorio de prueba.

```sh
(
  set -eu
  extension="$PWD/serve/pi_context/index.js"
  executable="$(command -v pi)"
  nodebin="$(dirname "$(command -v node)")"
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
  cd "$work"
  printf '%s\n' '{"id":"health","type":"get_state"}' |
    env -i HOME="$work" PI_CODING_AGENT_DIR="$work/agent" PATH="$nodebin" \
    "$executable" --offline --mode rpc --no-session --no-extensions \
    --no-builtin-tools --no-skills --no-prompt-templates --no-themes --no-context-files \
    -e "$extension" --transparent-compact --stable-history
)
```

La advertencia de Pi sobre falta de modelos es esperable. Para volver a Pi estándar, omití `-e` y los dos flags en el siguiente proceso. `--offline` impide operaciones de red de inicio. Este ejemplo solo solicita `get_state`. La extensión por sí sola no impide que Pi envíe una conversación al proveedor seleccionado si se hace inferencia.

## Qué cambia

**`--transparent-compact`** adapta [Transparent Context Compaction, §3.1](https://arxiv.org/pdf/2610.20116v2). Hay dos momentos distintos.

- En cada solicitud, `context_with_system` conserva el orden, los mensajes del sistema, las declaraciones y las llamadas. Solo reemplaza salidas textuales completas de al menos 512 bytes anteriores a los dos últimos grupos de herramientas. Permanecen visibles los errores declarados, los resultados de recuperación y los grupos incompletos. Los bloques privados de Pi sin firma se reemplazan por un aviso. Las firmas de proveedor se dejan intactas.
- En `/compact`, `session_before_compact` usa el corte que eligió Pi e incluye también el prefijo de turno dividido. Añade al checkpoint previo la prosa literal en orden, con rótulos de rol y marcadores en posición. Pi retiene la cola reciente. El checkpoint indica herramienta, llamada, estado de error y referencias. Los argumentos se recuperan como JSON del objeto recibido de Pi y las salidas como texto exacto. El razonamiento privado queda fuera del checkpoint y de la recuperación. La herramienta `recall_result` acepta solo una referencia, devuelve el texto sin prefijos e informa la procedencia en `details`. No busca en disco ni ejecuta las llamadas originales. Una confirmación de Pi activa las nuevas referencias. Un fallo conserva las anteriores.

**`--stable-history`** adapta [Residency Is Not Enough, §5 y figura 3](https://arxiv.org/pdf/2612.11419v2). Guarda huellas de la solicitud previa y las diferencias necesarias para reconstruir lo enviado. Solo posterga una omisión de herramienta previamente vista, fuera de los últimos dos mensajes y sin otros cambios. Reconoce marcadores internos o el contenido exacto `[Tool result truncated]` en un resultado emparejado. Nunca modifica texto del usuario para estabilizarlo. Sin un recorte solicitado, no actúa.

Se aplica el lote al reunir cinco omisiones, al superar cinco solicitudes de espera o si el tamaño proyectado supera 1,15 veces el pedido. Se comparan bytes UTF-8 del JSON de los mensajes. Este límite no garantiza un margen equivalente en tokens. Ediciones, reintentos, retrocesos y errores descartan el lote. Se omite la estabilización si quedan bloques de razonamiento privados o si hay más de 4096 mensajes. Un prefijo estable permite reutilización solo si el motor conserva y reutiliza su caché.

## Límites y seguridad

- Las referencias aleatorias valen en la misma rama y proceso. Las de la proyección corresponden a la solicitud actual. Las de checkpoint sobreviven a compactaciones transparentes sucesivas. Un cambio de rama, sesión o proceso, o una compactación nativa posterior, invalida el archivo en memoria.
- Cada archivo de recuperación, el de la solicitud y el de los checkpoints, tiene un máximo de 128 entradas y 4 MiB de texto UTF-8. Cada entrada admite 48 KiB. Un par completo de argumentos y resultado consume dos entradas de checkpoint. La estabilización limita a 4 MiB los textos previos y a otros 4 MiB los pendientes. Son límites sobre contenido, sin contar estructuras de JavaScript.
- El checkpoint usa un máximo de 256 KiB y un límite conservador de un byte por token de ventana disponible tras reservar la cola de Pi y la respuesta. Solo acepta prosa y resultados de un único bloque textual con pares completos. Ante contenido incompatible, exceso de presupuesto, instrucciones especiales de resumen o recuperación deshabilitada, el intento manual se cancela sin reemplazar el checkpoint anterior. En el umbral automático, si el método literal no cabe, Pi puede resumir de forma nativa. Ante desborde se usa la recuperación nativa de Pi. En esos casos se pierde la garantía de literalidad y recuperación.
- La extensión no guarda un índice ni resultados en archivos propios. Si se usa Pi con persistencia, Pi sigue guardando el historial, el checkpoint y cualquier respuesta de herramienta recuperada. Para los ensayos se usa `--no-session` o `SessionManager.inMemory()`.

## Banco y SDK

`policy.mjs` exporta `createContextPolicy({ transparent, stable })` y `recallTool`. Creá una instancia por sesión y llamá `project(historialCompleto)` con el original Pi u OpenAI en cada paso. Devuelve `{ messages, stats }`. `recall(ref)` da el texto y `source(ref)` da su procedencia. `reset()` borra la instancia de recuperación. Las opciones de `project` son `{ retry: true }` o `{ overflow: true }` para reenviar sin recortes pendientes.

Para pruebas sintéticas, `createBenchmarkPolicy(options, idDelCaso)` fija las referencias reproducibles, y `truncate: true` simula un agente que reduce resultados antiguos a los primeros 80 caracteres con aviso. Ninguna opción se expone en la CLI. Las estadísticas incluyen omisiones efectivas, ahorro de bytes de resultados, referencias, cantidad diferida, tamaño del lote aplicado y causa de reinicio.

`test-sdk.mjs` exporta `openSyntheticPi({ transparent, stable, streamFn, piCli })`. Usalo en un proceso con entorno aislado. `project` pasa los mensajes por el hook del SDK. `compact` agrega solo los mensajes nuevos y ejecuta `session.compact()` en memoria con `keepRecentTokens=1` para forzar cortes pequeños. Terminá cada ronda con un mensaje de usuario que Pi pueda conservar. `recall` invoca la herramienta de Pi y `close` libera la sesión temporal. El resumen estándar requiere un transporte explícito `streamFn` y falla en su ausencia.
