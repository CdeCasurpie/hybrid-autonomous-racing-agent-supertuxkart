# Evaluación y reproducción

## Qué mide cada prueba

| Prueba | Agente | Casos | Finalizó | Ganó | Puesto medio |
|---|---|---:|---:|---:|---:|
| D2 independiente, 7 bots | `@2170 + Guardia B` | 96 | 95 | 36 | 4,28 |
| D3 independiente, 7 bots | `@2170 + Guardia B` | 48 | 48 | 0 | 7,38 |
| Lighthouse, sin bots | Relevo sin catálogo | 1 | 1 | — | — |
| Lighthouse, 4 bots D2 | Relevo sin catálogo | 1 | 1 | 0 | 5 |

Las dos primeras filas provienen de las validaciones históricas a tres
vueltas: [D2](../results/historical/student-guard-b-d2.json) y
[D3](../results/historical/student-guard-b-d3.json), con manifiestos
[D2](../results/historical/val_d2_777001.json) y
[D3](../results/historical/val_d3_777002.json). El evaluador histórico usa
una penalización de puesto para las carreras sin finalización. En D2 el
tiempo medio fuera de pista fue 6,32 s; en D3, 11,30 s. No uses promedios
de tiempos entre pistas para comparar trazadas.

La demo de Relevo se grabó con `stk_agent play --video`. El registro
incluye configuración, motor, latencia y tiempo oficial: [Lighthouse
solo](../results/demo/relevo-lighthouse-solo.json),
[Lighthouse con tráfico D2](../results/demo/relevo-lighthouse-d2.json).
La posición 1 en
solitario es inherente a tener un solo kart, no una victoria competitiva.
En la CPU de la demo, 68,92 ms de cómputo medio por decisión superaron
los 33,33 ms del ritmo nominal de 30 Hz. El modo lock-step espera por
la política: la grabación representa tiempo simulado.

Para repetir la carrera con tráfico, usa
[`configs/demo-lighthouse-d2.json`](../configs/demo-lighthouse-d2.json)
en el comando `play` del README y un directorio de salida nuevo. Es una
sola observación, no una comparación estadística con el alumno histórico.

## Comparar Relevo y su alumno frente a D2

Con el peso histórico y Relevo ya construido como en el README:

```bash
python scripts/build_relevo.py --weights artifacts/student.pt --student-only \
  --out artifacts/student-guard-b --device cpu

for variant in student-guard-b relevo-demo; do
  env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=2 \
    python -m mkagent.known_route.khipu_eval \
    --manifest "artifacts/$variant/agent.json" \
    --tracks lighthouse hacienda scotland --seeds 187 421 907 \
    --bots 4 --workers 1 --out "runs/d2-$variant"
done
```

La matriz D2 es a una vuelta, con Amanda y cuatro rivales. No equivale a
las validaciones históricas de tres vueltas y siete rivales. Usa una
carpeta nueva al cambiar agente, tiempo límite, rivales o configuración:
el evaluador reanuda por pista y semilla y puede reutilizar filas antiguas.
Cada caso registra finalización, posición, distancia acumulada,
fotogramas fuera de pista y rescates. El
resumen separa `dnf` de `error`; no conviertas un error de infraestructura
en una derrota ni lo ocultes en el recuento.

Para una evaluación final, congela los pesos y parámetros antes de
seleccionar pistas y semillas de confirmación. Separa circuitos vistos
de inéditos y marca si se cargó un catálogo offline. Compara primeras
vueltas, finalización y puesto; compara tiempo solo entre corridas
con la misma pista, configuración y horizonte. Registra latencia y VRAM
en el hardware de entrega; no extrapoles de la demo CPU.

D3 es una extensión nativa del motor que requiere el helper de
[`bench_difficulty.py`](../mkagent/bench_difficulty.py). El `play` estándar
valida D0–D2. No usar D4: puede provocar una caída nativa.
