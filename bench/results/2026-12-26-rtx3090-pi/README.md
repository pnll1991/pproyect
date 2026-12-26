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
