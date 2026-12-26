## Decisiones

- Las tres opciones experimentales de Pi y Qwen4 son independientes y quedan apagadas por defecto. Usar [el lanzador aislado y el banco](bench/rtx3090/README.md). El binario de prueba se construye en `build/`, separado del ejecutable en uso.

## Aprendizajes

- [Pi 1.12](serve/pi_context/README.md) admite checkpoints literales y recuperación exacta en la misma rama y proceso. Una referencia pierde validez al cambiar de rama o sesión.
- La longitud de prefijo compartida mide reutilización potencial. Medir `cached` y `evaluated` del motor y separar la [copia aceptada tras el borrador](third_party/qwen4_fast/DRAFT_BRIDGE.md) de la búsqueda ordinaria. [Evidencia de verificación](bench/results/2026-12-26-rtx3090-pi/README.md).

- En la [prueba sintética de RTX 3090](bench/results/2026-12-26-rtx3090-pi/README.md#uso-recomendado-en-pproyect) DraftBridge conservó las salidas y benefició algunas ediciones. Conservar el historial completo mientras quepa y agrupar solo recortes necesarios. Ofrecer recuperación desvió ediciones literales hacia llamadas inválidas incluso con los informes presentes. Verificar por separado la recuperación y la respuesta final.

## Pendientes
