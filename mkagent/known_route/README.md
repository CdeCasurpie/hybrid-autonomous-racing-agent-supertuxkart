# VisualD3 con ruta conocida (experimental)

La política recibe solo RGB y usa los controles ya aplicados vía VisualD3/Relevo.
El catálogo se crea antes de correr. Confirmar que el concurso autoriza
precargar estos datos antes de preparar una entrega.

## Crear el catálogo

Con Python 3.11 y el entorno del proyecto, desde la raíz:

```sh
python -m mkagent.known_route.catalog --out /tmp/opencode/catalog-rutas
```

`--root` acepta carpetas de pistas con `quads.xml` y `graph.xml`; se puede
repetir, sin IDs duplicados. El importador conserva un ciclo principal dirigido,
no decide atajos. Informa los mapas que no pudo leer.

`--manual overrides.json` permite reemplazar el ciclo de un mapa existente:

```json
{"mi-pista": [[10, 20], [35, 20], [45, 38], [20, 50]]}
```

Si no hay referencia nativa, usar
`{"mi-pista": {"mask": "mi-pista.png", "cycle": [[10, 20], [35, 20], [45, 38], [20, 50]]}}`.
La máscara es binaria y debe tener el tamaño de `HUD_SHAPE`, sin iconos. Las
coordenadas XY son relativas al recorte del minimapa. Ordenar los puntos en
sentido de carrera y no repetir el primero al cerrar. En una X, dibujar cada
pasada en su lugar en la secuencia; no unir brazos solo porque coinciden en XY.
La máscara es la cinta visible del HUD, no un corredor físico.

## Correr una comparación

```sh
OMP_NUM_THREADS=2 python -m mkagent.known_route.lab \
  --catalog /tmp/opencode/catalog-rutas --track zengarden --seed 187 \
  --laps 2 --seconds 103 --out /tmp/opencode/rutas-zen-187
```

Cada variante corre en un proceso nuevo, secuencialmente. `classic` y `graph`
comparan VisualD3 sin respaldo; `baseline` y `hybrid` aíslan el cambio en Relevo;
`shadow` calcula propuestas sin intervenir. El JSON separa progreso del grafo
en píxeles, sector nativo de la carrera (solo evaluación), handoffs, salidas,
rescates y finalización. Usar Zengarden y XR591 para revisar ambas pasadas
de los cruces y Lighthouse como control. Comparar `shadow` con `baseline`
antes de interpretar cambios de `hybrid`.

### Límites actuales

- Solo ciclo principal y orientación normal, HUD estándar. No admite mapa girado
  ni inversión automática. Ajusta pequeñas diferencias de traslación y escala,
  y exige una coincidencia estable; si no reconoce, conserva VisualD3/Relevo.
- La escala de registro es de referencia a HUD, **no** una calibración
  metros/píxel del controlador. Las distancias físicas se siguen calibrando
  visualmente, como antes. No se tocan gas, tráfico ni derrape.
- Un cruce no añade conexiones. La continuidad limita los candidatos de tramo;
  ante falta de evidencia o rescate, se relocaliza. Si no hay una ruta
  utilizable, el híbrido pasa por las reglas existentes de cesión y retorno.
- No hay validación de superioridad contra siete D3. Esta variante no
  sustituye los ZIP de entrega.

## Pistas anunciadas: Hacienda y Scotland

Ambas vienen en STK 1.5 (sin descarga adicional). Crear el catálogo con
`--tracks hacienda scotland`. Para el HUD estándar de 640×360, el motor
dibujará el mapa con ancho `180 × 360/480 = 135 px`. Al dividir por la
mayor extensión XZ de cada referencia, resulta **0.42417349 px/m** en
Hacienda y **0.32291243 px/m** en Scotland. Son valores de referencia,
no constantes para cualquier resolución o formato de cámara. El ajuste
visual por mapa puede modificar esa escala; una ruta manual sin geometría
métrica mantiene la calibración visual.

El laboratorio acepta `--bots 0..4`; `--difficulty 0` es Fácil. Comparar
`baseline hybrid metric turbo1 turbo2` con misma semilla, vuelta, kart y
rivales. `hybrid` usa el grafo con calibración visual, `metric` usa la
escala del catálogo tras reconocer la pista; `turbo1` y `turbo2` solo
cambian cuándo conviene soltar o sostener el derrape sobre `metric`.
Registran tiempos, puesto, rescates y derrapes por sector. El nivel de
turbo registrado es una **estimación** basada en duración, no una lectura
del estado nativo. `measured_hud_scale` comprueba la escala fuera de línea:
ajusta posición RGB del marcador contra XZ nativa sin pasar esta última
a la política.

En Hacienda, los modos métricos también prueban un arranque alternativo: con el mapa
confirmado, el marcador estable en la parrilla y el reloj RGB avanzando,
inicializan rumbo y escala desde el grafo sin esperar el pulso recto. El
laboratorio permite comparar `student` (@2170 sin el clásico) y anota
las primeras posiciones, órdenes y pérdidas de marcador para diagnosticar
los fallos de salida. No se usa la posición nativa para arrancar. En
Scotland el laboratorio conserva el arranque de Relevo: las primeras
pruebas con arranque desde el grafo no terminaron contra dos ni tres bots.

Matriz de puntuación del anuncio: Hacienda `--bots 0` y `--bots 1`;
Scotland `--bots 2`, `--bots 3` y `--bots 4`. Repetir las mejores variantes
con semillas que no se hayan usado para seleccionar. Priorizar victorias
y finalizaciones, luego rescates/salidas y tiempo. No activar un modo
de derrape solo porque estime más turbos.

Primer control (una vuelta, Amanda, semilla 187, cuatro bots Fácil,
Scotland): Relevo terminó primero en 83.700 s, con 28 fotogramas fuera
de pista; el híbrido con grafo y escala visual terminó primero en
80.820 s, con 0. La comprobación offline en esa segunda carrera midió
0.32331 px/m (error mediano 0.38 px), frente a 0.32291 px/m en el
catálogo. Es un resultado emparejado, no una garantía ni una selección
de turbo. En Hacienda, el ensayo de arranque de 14 s con un bot
arrancó a los 5.2 s de sesión, pero tuvo salidas de pista y no valida
la finalización.

Contra un bot Fácil en Hacienda (semilla 187), el `student` independiente
ganó en **66.805 s**; el híbrido con arranque métrico no mostró la misma
fiabilidad. Por eso `--mode cup` usa el reconocimiento previo a la salida
para seleccionar **@2170 en Hacienda** y **Relevo con grafo en Scotland**.
Es un candidato separado que todavía requiere carreras propias y semillas
nuevas: los dos resultados de selección no validan el selector completo.

### Relevo con representación de pista fija

`--mode map` utiliza `MapRelevo`, sin la selección neuronal por pista de
`cup`. Una vez registrado el HUD, el clásico usa el ciclo dirigido y una
huella del driveline precalculada. Los píxeles nuevos del HUD no redibujan
esa huella; se siguen leyendo para localizar el kart y observar tráfico.
En Hacienda prueba el arranque métrico por marcador y tangente. Si falta
una localización o un arco viable, el respaldo funciona con el mismo
mecanismo de cesión de Relevo. La huella representa el driveline, no los
bordes físicos ni la adherencia que realmente encuentra el kart.

Para las pruebas más exigentes, repetir `baseline hybrid map` con
`--difficulty 2` y `--difficulty 3`, usando `--bots 1` en Hacienda y
`--bots 4` en Scotland. D3 se selecciona con la misma inyección nativa
que `mkagent.bench_difficulty`, sin modificar el toolkit ni el agente.

La búsqueda `python -m mkagent.known_route.search_win --catalog CATALOGO
--champion-dir CAMPEON --out RESULTADOS` ejecuta una matriz de variantes
Relevo y semillas, secuencialmente, contra cuatro bots D2 simultáneos.
Reutiliza resultados completos; guarda un `win.json` solo si la política
terminó primera. En `sprint` y `sprint-map`, solo el clásico puede pedir
nitro, en recta suficientemente visible, sin freno, derrape ni aviso de
tráfico cercano. Si se agota la matriz sin victoria, el resultado es
un fallo explícito; no se interpreta como éxito.

### Trazada preparada antes de competir

Al construir un catálogo nativo, `racing_line.py` toma las secciones del
driveline en su propio orden, concentra el margen en el ancho permitido y
optimiza una línea periódica de menor curvatura. Mantiene el centro en la
parrilla y reserva espacio respecto del límite de los quads. Esta es una
trazada de partida, no un certificado de bordes físicos ni de tiempo por
vuelta. El gráfico de referencia no se usa para leer la pose real.

`--mode race-line` mantiene el cursor sobre el eje dirigido para localizarse,
pero el planificador recibe la trazada optimizada y vuelve a calcular freno,
gas y derrape según el estado visual, con la cesión normal de Relevo.
`race-line-turbo` prueba además liberación predictiva de turbo 1. Usar un
catálogo regenerado y comparar `hybrid race-line race-line-turbo` con la
misma semilla, kart y rivales. El JSON registra tiempo del rival más rápido
si ya terminó, fotogramas en que el clásico planificó con la trazada, y
salidas y rescates. Una vez localizada la pérdida por sector, lo siguiente
es calibrar entradas, puntos de frenada y liberaciones contra esos tiempos,
no aplicar un límite de velocidad global.

### Arranque neuronal y calibración en movimiento

`--mode rolling` prueba Relevo con `neural_start: true`: espera dos
lecturas coherentes del reloj RGB, deja salir al respaldo sin esperar el
icono y estima rumbo y escala desde una secuencia continua de marcador y
velocímetro. No copia el pulso recto ni supone que el kart vaya en línea
recta si las medidas no encajan. Solo tras la confirmación normal de
Relevo vuelve el mando al clásico. El JSON registra primera aceleración,
primera pose y primera devolución de mando por separado.

Para diagnosticar Hacienda contra cuatro D2:

```sh
OMP_NUM_THREADS=2 python -m mkagent.known_route.lab \
  --catalog unused --track hacienda --seed 421 --bots 4 --difficulty 2 \
  --laps 1 --seconds 95 --mode rolling rolling-beam rolling-reacquire \
  --out /tmp/opencode/relevo-hacienda-sectores
```

`rolling` es el control con el arranque de la entrega. `rolling-beam`
mantiene varios candidatos visuales hasta distinguir el marcador;
`rolling-reacquire` también intenta recuperar posición y rumbo en marcha
tras perderlo, sin cambiar la escala ya calibrada. Ambos son candidatos,
no sustituciones de la entrega. `sector_analysis` compara 12 sectores
con el rival mejor posicionado al cierre, registra controles aplicados y
deja `null` cuando no se observó el cruce. La telemetría nativa se usa
para puntuar, nunca para entregar una posición a la política.
