# Arquitectura: dos conductores, un mando

La entrada del agente es un cuadro `uint8` de **360 × 640 × 3** con HUD.
El simulador avanza a 60 Hz y la política toma 30 decisiones por segundo.
El estado nativo se usa en entrenamiento o evaluación, no en `act(rgb)`.
El límite del proyecto para inferencia es 5 GB de VRAM.

```mermaid
flowchart LR
  RGB["RGB + HUD"] --> Vis["VisualD3: marcador, movimiento, ruta y plan"]
  RGB --> NN["Alumno @2170: ResNet-18, 3 cuadros e historial"]
  Vis --> Gate["Supervisor Relevo"]
  NN --> Gate
  Gate --> Act["Acción aplicada"]
  Act --> Vis
  Act --> NN
```

## VisualD3

1. Busca el kart y su icono, lee el velocímetro y estima movimiento y escala
   con observaciones consecutivas y el control anterior.
2. Acumula evidencia de la cinta del minimapa y obtiene un arco local.
   La cinta no representa bordes físicos. Un cruce proyectado no permite
   inferir por sí solo qué dos brazos de la ruta están conectados.
3. El planificador compara alternativas de giro, gas, costa, freno y derrape.
   El tráfico puede obligar a ceder el paso. La propuesta incluye información
   sobre la validez del arco.

Puntos de entrada: [`VisualD3Agent`](../mkagent/minimap_d3.py),
[`MapFusion`](../mkagent/minimap_map_fusion.py) y
[`D3Planner`](../mkagent/minimap_d3_plan.py). Aquí «D3» en el nombre del
controlador no es un resultado contra los bots nativos de dificultad 3.

## Alumno y supervisor

El alumno V1 codifica tres cuadros de 256 × 144 y usa el historial de acción.
Su cabeza auxiliar estima, entre otras señales, velocidad y un puntaje de
permanencia en pista. Guardia B usa ese puntaje (no es una probabilidad
calibrada): por defecto, menos de 0,5 durante 60 llamadas consecutivas,
después del calentamiento, puede activar rescate. También hay guardias por
baja velocidad o por imagen casi inmóvil.

[`RelayGate`](../mkagent/minimap_relay.py) cede el mando si falta escala, hay
demasiada incertidumbre de pose, no hay un arco utilizable o el plan no
avanza a baja velocidad. Para devolverlo exige, por defecto, **ocho
fotogramas fiables y consecutivos**, con rumbo coherente. Una cesión
deliberada al tráfico no equivale a una pérdida de localización. Ambas ramas
se actualizan con el control que **sí** se aplicó; solo un rescate ejecutado
reinicia la localización. La rama neuronal del híbrido no activa derrape,
nitro, disparo ni cámara trasera durante el relevo.

La demo usa `neural_start: true`: tras confirmar visualmente el verde,
el alumno puede arrancar antes de que haya pose clásica; el controlador
clásico calibra rumbo y escala mientras el kart se mueve.

## Qué queda fuera del paquete de la demo

[`known_route/`](../mkagent/known_route/README.md) prueba ciclos dirigidos,
huellas fijas y trazadas obtenidas offline. Puede resolver ambigüedades del
grafo observado, pero no es el mismo régimen que conducir una pista sin
referencia previa. La demo no carga ese catálogo. La telemetría nativa de
los laboratorios es instrumentación, no una entrada al agente.
