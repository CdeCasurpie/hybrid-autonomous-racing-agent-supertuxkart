# Entrenamiento: del simulador al alumno RGB

El pipeline principal no entrena Relevo de punta a punta. Entrena al
**alumno** y luego lo acopla al controlador visual y al supervisor.

```mermaid
flowchart LR
  Native["Bots nativos: estado y controles"] --> BC["Clonación del profesor"]
  BC --> PPO["PPO del profesor"]
  PPO --> D["Destilación DAgger: etiquetas del profesor en estados visitados"]
  RGB["RGB renderizado"] --> D
  D --> S["PPO del alumno RGB"]
  State["Estado nativo: recompensa y crítico"] --> S
  S --> Pack["Checkpoint + Guardia B"]
  Pack --> Relay["Relevo: alumno + VisualD3"]
```

## 1. Datos

[`collect_bots.py`](../mkagent/collect_bots.py) consulta la acción aplicada
por cada bot y guarda características privilegiadas y acciones discretizadas
en NPZ. No necesita renderizar para entrenar al profesor.
`bot_demo_v2.py` y `v4/record.py` cubren otros formatos de captura, incluido
RGB con etiquetas. No confundir acción aplicada con la intención previa
a la física, que el bot nativo no expone.

Para capturar demostraciones humanas nuevas:

```bash
python -m mkagent.v4.collect_human collect \
  --config MarioKar/configs/collect.json --keymap MarioKar/configs/keymap.yaml \
  --group demo --driver piloto --episodes 1 --tracks zengarden \
  --out runs/human
```

La captura humana necesita una ventana. El wrapper conserva la interfaz y
desactiva las variables de pantalla solo para el motor hijo. Un episodio
completo contiene metadatos, video RGB, HDF5 con estado/controles y
alineación cuadro-tick, geometría, sumas y `READY.json`. No entrenar con
carpetas `.partial` como si fueran episodios completos.

## 2. Profesor: piloto de colección y clonación, seguido de PPO

Desde la raíz, con los requisitos del README:

```bash
unset DISPLAY WAYLAND_DISPLAY
export OMP_NUM_THREADS=2
python -m mkagent.collect_bots --out runs/piloto/bots --run-dir runs/piloto/colector \
  --races 4 --workers 1 --laps 1 --num-karts 4 --max-seconds 75
python -m mkagent.train_bc --data runs/piloto/bots \
  --out runs/piloto/bc --epochs 1 --batch 4096 --device cpu
python -m mkagent.train_ppo --init runs/piloto/bc/teacher_bc.pt \
  --out runs/piloto/profesor --workers 1 --learners 1 --rollout 256 \
  --total-steps 4096 --critic-warmup 0 --minibatch 256 --device cpu
```

El profesor es un MLP sobre características relativas al kart, con cabezas
discretas por control. BC aprende las acciones de los bots y PPO ajusta el
comportamiento en carreras con recompensa de progreso y otros términos.
El piloto local procesó **27.469 muestras** de cuatro carreras, ejecutó
una época de BC y completó **16 actualizaciones PPO / 4.096 pasos** en
CPU. Los dos episodios observados durante PPO no finalizaron: es una
prueba de funcionamiento del pipeline, no un profesor competitivo.
Para reproducir los experimentos grandes, usar `--help` y conservar
parámetros, semillas, logs y checkpoints de cada cambio de población.

## 3. Alumno: destilación y refinamiento

Estos módulos históricos usan CUDA. La primera destilación puede descargar
la inicialización ImageNet de ResNet-18. Los comandos siguientes ilustran
una corrida pequeña, no recrean bit a bit los pesos de `@2170`:

```bash
python -m mkagent.distill --teacher runs/piloto/profesor/last.pt \
  --out runs/piloto/destilacion --workers 1 --learners 2 \
  --ring 4096 --batch 32 --min-fill 256 --total-updates 16
python -m mkagent.rl_student --init runs/piloto/destilacion/last.pt \
  --teacher runs/piloto/profesor/last.pt --out runs/piloto/alumno \
  --workers 1 --learners 2 --minibatch 64 --hours 0.05
python scripts/build_relevo.py --weights runs/piloto/alumno/last.pt \
  --out artifacts/relevo-piloto
```

La destilación mezcla conductor profesor y alumno para etiquetar también
estados en los que el aprendiz realmente cae. Ajusta cabezas de acción y
objetivos auxiliares. En PPO, el actor observa RGB e historial; la
recompensa y el crítico pueden usar información privilegiada. En el cálculo
de log-probabilidad, entropía y KL no se deben contar los controles forzados
por el entorno. Los cortes del buffer no son terminales de carrera.

## 4. Ramas de investigación

- V3: `mkagent.v3` exporta geometría y compara oráculos con el alumno. Son
  diagnósticos: no se añaden como fuente de datos en inferencia.
- V4: `mkagent.v4.pretrain` incorpora objetivos visuales auxiliares; después
  `mkagent.v4.train_ppo` prueba el alumno temporal con GRU y costes
  separados. Su checkpoint no sustituye automáticamente al de Relevo.
- V5: `mkagent.v4.train_ppo --competitive` introduce configuración y
  recompensa competitivas. `mkagent.train_road_student` explora la
  permanencia en pista como problema aparte.

En sesiones nuevas, inicializa el motor una vez antes de arrancar varios
workers para no solapar descargas. Mantén pocas cámaras por máquina; los
procesos nativos pueden colgarse o caer. `RobustPool` y `VecRace` aíslan los
trabajadores, en vez de compartir una cola de `multiprocessing`.
