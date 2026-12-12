# Cómo llegamos a Relevo

El reto no era minimizar la pérdida de entrenamiento: era terminar y
competir con un agente RGB que también pudiera conducir fuera de las pistas
usadas para elegirlo.

| Etapa | Pregunta | Resultado y decisión |
|---|---|---|
| Profesor privilegiado | ¿Se puede aprovechar el manejo nativo sin enseñar al alumno el estado del motor? | Capturamos controles aplicados y entrenamos BC y PPO. Los runs de población permitieron probar recompensas y currículos sin cambiar el contrato del alumno. |
| Alumno visual | ¿Basta imitar al profesor? | Destilamos en estados visitados durante la conducción y ajustamos con PPO. La referencia histórica fue `rl_v1c@2170`; el sufijo `2175` de un archivo histórico no es su actualización real. |
| Guardia B | ¿Cómo recuperar un kart que no progresa fuera de pista? | El puntaje auxiliar redujo tiempo fuera de pista en D2 y ayudó donde había atascos. No mejoró de forma concluyente el puesto en validación independiente. |
| V3: oráculos | ¿Faltaba sobre todo percepción geométrica? | El oráculo no convirtió la geometría perfecta en una ventaja universal. Control, ritmo y maniobras siguieron siendo cuellos de botella. La pose nativa quedó fuera del agente. |
| V4/V5 y datos humanos | ¿Más memoria o supervisión arreglan las maniobras? | Hubo mejoras de tiempo en algunas pistas y retrocesos en otras. Un especialista de derrape calibrado con historial humano dejó de activar el botón al realimentar su propia predicción; la prueba offline no equivalía a conducir. No sustituimos el alumno de referencia por esos resultados. |
| VisualD3 | ¿Puede el propio HUD servir para anticipar? | La cinta persistente, el velocímetro y el planificador permitieron vueltas rápidas en solitario. Cruces proyectados, fondo adverso y marcadores superpuestos revelaron cuándo la ruta dejaba de ser fiable. |
| Relevo | ¿Puede el alumno resolver intervalos en los que el clásico no tiene evidencia suficiente? | El híbrido mantiene las dos ramas activas, añade una condición de salida de cada modo y registra diagnósticos. Después probamos arrancar con el alumno y calibrar al clásico sin esperar inmóvil. |
| Rutas conocidas | ¿Una referencia offline resuelve cruces y permite una mejor trazada? | Se probaron ciclos dirigidos, registro visual, huella fija y trazada, por separado de Relevo sin catálogo. No hay evidencia para declarar superioridad general frente a siete D3. |

## Ejemplos de cómo interpretar la evidencia

- **Guardia B:** en la selección D3 la finalización pasó del 87,5 % al
  100 %. En otro conjunto de 48 carreras, la referencia anterior ya
  terminaba el 98 %. El margen adicional fue pequeño; no fue una mejora
  general del puesto. Véanse [los datos de evaluación](evaluacion.md).
- **Velocidad sin tráfico:** VisualD3 con derrape sostenido obtuvo
  50,671 s en Ampfing y 40,167 s en Lighthouse en ensayos iniciales en
  solitario (Amanda, semilla 187). Esos ensayos no son la demo posterior
  de Relevo ni una comparación de carrera con rivales.
- **Ruta conocida:** un ensayo emparejado en Scotland, Amanda, semilla
  187 y cuatro bots Fácil dio 83,700 s al Relevo de control y 80,820 s
  al híbrido con grafo y escala visual. Ambos ganaron **ese ensayo**.
  No implica que el catálogo mejore en otras pistas ni dificultades.
- **Generalización:** cuando dos tramos se cruzan en el minimapa, tener
  el mismo `(x, y)` no implica tener el mismo progreso de vuelta. El
  catálogo separa los tramos por orden; la versión sin catálogo debe
  resolverlos con continuidad visual o delegar.

Los nombres de los experimentos y las instrucciones de ruta conocida están
en [`mkagent/known_route/README.md`](../mkagent/known_route/README.md).
El [código de entrenamiento](entrenamiento.md) y las configuraciones se
mantienen separados de los pesos y grabaciones privadas.
