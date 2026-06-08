# OpenCode Model Router Plugin

Plugin de OpenCode para routing automático de modelos basado en clasificación de tareas.

## Funcionalidad

Detecta automáticamente el tipo de tarea del usuario y selecciona el modelo apropiado:

- **Tareas de implementación** → `claude-3.5-sonnet` (alta calidad)
- **Preguntas conceptuales** → `claude-3-haiku` (bajo consumo)

## Uso

### Automático

El plugin clasifica automáticamente cada mensaje:

```
"Implementa DMA para SPI2" → claude-3.5-sonnet
"¿Qué es un mutex?" → claude-3-haiku
```

### Manual (override)

Usa los comandos explícitos:

```
/qa ¿Cómo funciona FreeRTOS?
/deep Implementa un scheduler custom
```

## Patrones de clasificación

### Alta calidad (deep)
- Verbos: implement, add, create, fix, refactor, debug, review
- Keywords: multi-file, complex, architecture

### Bajo consumo (qa)
- Verbos: what, how, why, explain, compare, when, where
- Keywords: concept, definition, overview, summary

## Configuración

Edita `MODEL_MAP` en `index.js` para cambiar los modelos:

```javascript
const MODEL_MAP = {
  deep: { providerID: 'anthropic', modelID: 'claude-3.5-sonnet' },
  qa: { providerID: 'anthropic', modelID: 'claude-3-haiku' },
  quick: { providerID: 'anthropic', modelID: 'claude-3-haiku' },
};
```

## Instalación

El plugin se carga automáticamente desde `opencode.json`:

```json
{
  "plugin": [
    "./plugins/model-router"
  ]
}
```

## Logs

El plugin imprime en consola:
- `[model-router] Classified as: qa`
- `[model-router] Using model: anthropic/claude-3-haiku`

## Limitaciones

- La clasificación es basada en patrones regex (no usa ML)
- El modelo por defecto es `deep` si no hay match
- No funciona si el usuario especifica modelo explícitamente
