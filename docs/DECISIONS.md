# Decisiones de arquitectura

## ADR-001 — Estructura, dependencias y errores

El layout `src/` evita que los tests importen por accidente un paquete desde la raíz.
Elegimos FastEmbed con ONNX frente a PyTorch para reducir el peso de la instalación.
Unificamos los errores en `{"error": {"code": "...", "message": "..."}}` para que
los clientes puedan procesarlos sin depender del formato de cada excepción.
