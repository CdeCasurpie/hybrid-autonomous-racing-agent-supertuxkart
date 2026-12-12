# Hybrid Autonomous Racing Agent — SuperTuxKart

**Autores:** César Perales y Melisa Rivera.

Agente autónomo para **SuperTuxKart**, desarrollado como proyecto final de
Deep Learning en UTEC. Relevo combina un controlador que interpreta el
minimapa con un alumno neuronal. Ambos reciben la imagen RGB del juego;
un supervisor decide quién tiene el mando.

[![GIF: Relevo conduce una curva de Lighthouse en solitario; se ven el minimapa y el velocímetro](media/relevo-lighthouse-preview.gif)](media/relevo-lighthouse-solo.mp4)

*Vista previa de 6 segundos de una vuelta real. Haz clic para ver la grabación completa.*

**[Ver la vuelta completa](media/relevo-lighthouse-solo.mp4)** ·
[Ver un extracto de 12 s](media/relevo-lighthouse-clip.mp4) ·
[Ver la carrera contra cuatro bots D2](media/relevo-lighthouse-d2.mp4) ·
[Consultar el registro de la carrera](results/demo/relevo-lighthouse-solo.json)

La vuelta completa es una captura sin cortes de **Lighthouse, Amanda, semilla
187 y sin rivales**. El tiempo oficial de la vuelta fue **35,947 s**; el
video dura 41 s porque incluye la salida. En la segunda grabación, con
cuatro bots D2, Relevo terminó **5.º de 5 en 40,204 s**.
Ambas usan arranque neuronal y **no cargan un catálogo de rutas**.
El video no marca en pantalla qué rama conduce en cada instante.

## Arquitectura de Relevo

```mermaid
flowchart TB
    RGB["Observación xₜ · RGB + HUD<br/>360 × 640 × 3 · uint8 · 30 Hz"]

    subgraph VIS["A · VisualD3 — control geométrico"]
        HUD["Marcador, cinta y velocímetro del HUD"]
        EST["Estado visual estimado<br/>pose, escala, velocidad e incertidumbre"]
        PLAN["Ruta local observada + planificador<br/>giro, gas, freno y derrape"]
        HUD --> EST --> PLAN
    end

    subgraph NET["B · Alumno @2170 — política aprendida"]
        STACK["3 cuadros a 144 × 256<br/>apilado de 9 canales"]
        ENC["ResNet-18 · vector visual de 512"]
        FUSE["Fusión MLP<br/>vector visual + acción previa codificada (8)"]
        HEAD["Cabeza latente de acción<br/>logits por control → muestreo"]
        AUX["Cabeza auxiliar<br/>velocidad y puntaje de pista → Guardia B"]
        STACK --> ENC --> FUSE --> HEAD
        FUSE --> AUX
    end

    RGB --> HUD
    RGB --> STACK
    PLAN -->|"acción clásica + validez del plan"| GATE
    HEAD -->|"acción neuronal"| GATE
    AUX -->|"solicitud de rescate"| GATE
    GATE["C · Supervisor Relevo<br/>conmuta por confianza, no promedia acciones"]
    GATE --> ACT["Una acción ejecutada aₜ<br/>se mantiene 2 ticks del simulador"]
    ACT --> STK["SuperTuxKart · 60 Hz"]
    STK -->|"observación xₜ₊₁"| RGB
    ACT -.->|"acción aplicada aₜ para la próxima decisión"| EST
    ACT -.-> FUSE
```

**Figura 1. Inferencia del agente grabado.** Las flechas discontinuas
realimentan la acción que sí llegó al motor, no las propuestas descartadas.
La rama clásica reconstruye una ruta local a partir del HUD; esta variante
no usa un catálogo offline. El profesor y la telemetría privilegiada
pertenecen al [pipeline de entrenamiento](docs/entrenamiento.md), no a
este diagrama.

- **VisualD3** estima movimiento a partir del marcador y el velocímetro
  del HUD. Usa el arco visible para anticipar giro, freno y derrape.
- **Alumno `@2170`**: una ResNet-18 con tres cuadros e historial de control,
  entrenada por destilación y ajustada con PPO. También puede conducir
  sin el controlador clásico.
- **Relevo** entrega el mando al alumno cuando la localización o la ruta
  no son fiables. En la demo, el alumno también puede arrancar tras
  detectar el verde, antes de que el clásico tenga una pose válida.
  El retorno exige ocho cuadros fiables y consecutivos con rumbo coherente.
  [Detalles del supervisor y sus excepciones](docs/arquitectura.md).

El profesor de entrenamiento usa datos del simulador; **el agente no los
recibe en carrera**. La referencia histórica es el alumno con Guardia B,
no Relevo. En sus validaciones independientes, ese alumno obtuvo
**36/96 victorias y 95/96 finalizaciones en D2**; en D3 terminó **48/48**
pero no ganó. Son resultados del alumno, no del híbrido.
[Protocolo, datos y límites](docs/evaluacion.md).

## Ejecutar la demo

En Linux x86-64, activa un entorno con **Python 3.11** y coloca el toolkit
`MarioKar` del curso (0.6.8) en la raíz. No uses la versión upstream del
motor si quieres reproducir exactamente el entorno de la demo.

```bash
(cd MarioKar && python install.py)
python -m pip install -r requirements-project.txt
env -u DISPLAY -u WAYLAND_DISPLAY python -m stk_agent doctor \
  --engine --look-back --config MarioKar/configs/test_collect.json
```

Si tienes el checkout local original y su alumno `submission/`:

```bash
python scripts/build_relevo.py --champion-dir submission \
  --out artifacts/relevo-demo --device cpu
env -u DISPLAY -u WAYLAND_DISPLAY OMP_NUM_THREADS=2 python -m stk_agent play \
  artifacts/relevo-demo/agent.json --config configs/demo-lighthouse.json \
  --out runs/relevo-lighthouse --video
```

Si solo tienes el peso original, guárdalo en `artifacts/student.pt` y
usa `--weights artifacts/student.pt` en lugar de `--champion-dir submission`.
El adaptador ya está en el repositorio. Consulta el
[registro de artefactos](docs/artefactos.md) para verificar el hash y las
opciones si no tienes acceso al peso histórico.
El comando guarda `view_0.mp4` y `result.json`; usa un directorio de salida
nuevo en cada repetición. El modo CPU genera video en tiempo simulado,
pero en la máquina de la grabación no condujo en tiempo real.

Para ejecutar las pruebas del proyecto: `python -m pytest -q`.

## Documentación

| Si quieres… | Empieza aquí |
|---|---|
| Entender percepción, control y cesión de mando | [Arquitectura](docs/arquitectura.md) |
| Capturar datos y reconstruir profesor y alumno | [Entrenamiento](docs/entrenamiento.md) |
| Entender qué probamos y por qué cambiamos de enfoque | [Historia de experimentos](docs/experimentos.md) |
| Repetir una prueba y comparar resultados | [Evaluación](docs/evaluacion.md) |
| Verificar pesos, videos y qué se puede distribuir | [Artefactos y publicación](docs/artefactos.md) |
