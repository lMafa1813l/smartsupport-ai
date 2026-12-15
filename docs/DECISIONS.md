# Decisiones de arquitectura

## ADR-001 — Estructura, dependencias y errores

El layout `src/` evita que los tests importen por accidente un paquete desde la raíz.
Elegimos FastEmbed con ONNX frente a PyTorch para reducir el peso de la instalación.
Unificamos los errores en `{"error": {"code": "...", "message": "..."}}` para que
los clientes puedan procesarlos sin depender del formato de cada excepción.

## ADR-002 — Entrenamiento sintético y evaluación curada

Generamos entrenamiento con semilla 42 y reservamos 80 consultas redactadas por separado.
Descartamos dividir al azar las variantes porque compartirían frases entre ambos conjuntos.
Cada síntoma cubre las cuatro prioridades con señales explícitas de impacto para evitar
que la categoría determine la urgencia y poder evaluar ambas tareas por separado.
