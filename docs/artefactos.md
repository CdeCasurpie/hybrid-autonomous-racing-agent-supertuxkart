# Artefactos, dependencias y publicación

## Identidad de la demo

- Alumno: `rl_v1c@2170` con el adaptador de Guardia B. El peso exacto
  de `submission/weights/student.pt` tiene SHA-256
  `43a08a89da9372406c265cdcfbdfe9f04263ea7a60cee9542a9536e2a8b428e9`.
- Híbrido: `agent.json` generado por el [empaquetador](../scripts/build_relevo.py)
  con `neural_start: true`, CPU y sin catálogo. El
  [manifiesto SHA-256](../results/demo/relevo-SHA256SUMS) identifica los
  archivos del paquete que se usó, incluido el peso.
- Motor: toolkit del curso `stk_agent` 0.6.8; motor
  `PySuperTuxKart2 0.7.4+lookback.1` / STK 1.5. La instalación oficial
  selecciona y valida el wheel nativo apropiado para Python 3.11.
- Video: salida del toolkit, reencodificada a H.264, 640 × 360, 30 fps,
  sin audio. El extracto empieza en el segundo 12 de la grabación completa.
  La miniatura es un cuadro de la grabación, no una ilustración generada.
  Verifica los archivos con `sha256sum -c results/demo/media-SHA256SUMS`
  desde la raíz.

Si cuentas con el peso y el entorno del curso, reconstruye el paquete y
verifica su contenido desde su directorio con `sha256sum -c SHA256SUMS`.
Si no tienes el peso, puedes entrenar uno compatible siguiendo la
[receta del alumno](entrenamiento.md), pero no obtendrás el mismo agente
ni necesariamente los mismos tiempos.

## Qué va en la copia de publicación

Código propio, documentación, resultados seleccionados, configuraciones,
plantillas visuales de ejecución y las capturas demostrativas. No incluye
el toolkit docente, episodios humanos, datasets masivos, checkpoints,
credenciales, informes internos ni el historial de Git local. Los videos
son material de demostración del proyecto y muestran contenido de
[SuperTuxKart](https://supertuxkart.net/).

```bash
python scripts/export_repo.py --out artifacts/mariokar-relevo
```

El destino debe ser nuevo. Este comando copia solo los archivos
seleccionados; no inicializa un remoto, no sube nada y no altera el
proyecto original. Después de confirmar permisos, inicializa Git en esa
copia y revisa `git status --short` antes del primer commit.

Antes de hacer pública la copia, los autores deben confirmar la licencia
del código propio y el permiso de redistribución aplicable a plantillas,
videos y, si se quiere adjuntar, al peso histórico. No se concede una
licencia nueva sobre esos materiales desde este repositorio. Publica un
peso aprobado como artefacto de una GitHub Release con su hash, no como
archivo del historial de Git. Si el toolkit solo está autorizado para el
curso, indícalo como dependencia externa.
