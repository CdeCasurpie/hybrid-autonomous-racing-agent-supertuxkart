"""Live recognition and optional straight pulse diagnostic; writes no video."""
import argparse
from collections import deque
from math import isfinite
from pathlib import Path

import cv2 as cv
import numpy as np
from stk_agent.config import Participant
from stk_agent.engine import Engine
from stk_agent.types import Action
from .bench_difficulty import settings_with_difficulty
from .minimap_d3 import VisualD3Config, VisualD3Pulse, make_visual_d3_driver, new_map_memory
from .minimap_fast import PaceConfig, make_fast_driver, save_trajectory
from .minimap_lap import make_lap_driver
from .minimap_pulse import GAS, StraightPulse, calibration_result, ego_xz, observe_start
from .minimap_start import (
    SEARCH_FROM_SECONDS, X0, Y0, MarkerTemplates, crop_hud, scores, templates, track_mask,
)
from .minimap_world import STAGE_SECONDS, make_driver


def main():
    import os
    import pygame

    root = Path("research_v4/kart_gallery")
    icons = MarkerTemplates()
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="ampfing")
    p.add_argument("--karts", nargs="+", choices=sorted(icons.templates), default=["tux", "amanda"])
    p.add_argument("--slot", type=int, choices=range(8), help="Starting slot; defaults to the back of the grid")
    p.add_argument("--seed", type=int, default=42, help="First race seed; incremented per kart")
    p.add_argument("--difficulty", type=int, choices=range(4), default=2)
    p.add_argument("--solo", action="store_true", help="One kart, without traffic")
    p.add_argument("--pulse", action="store_true", help="After locating the icon, accelerate straight for 1.5 s")
    p.add_argument("--world", action="store_true", help="Run the short solo world-model trial after the pulse")
    p.add_argument("--lap", action="store_true", help="Lap mode with experimental wall clearance")
    p.add_argument("--laps", type=int, choices=(1, 2, 3),
                   help="Race laps in --lap (default: 3 with --memory, otherwise 1)")
    p.add_argument("--fast", action="store_true", help="In --lap, anticipate turns and accelerate on straights")
    p.add_argument("--visual-d3", action="store_true", help="Experimental RGB d3-style planner; implies --lap")
    p.add_argument("--d3-drift", choices=("off", "short", "auto"), help="Visual d3 drift policy (default: off)")
    p.add_argument("--d3-sustained", action="store_true", help="Use the new sustained-skid planner")
    p.add_argument("--d3-no-countersteer", action="store_true", help="Ablate countersteering in --d3-sustained")
    p.add_argument("--visual-map", action="store_true", help="Build and display the occlusion-aware RGB map")
    p.add_argument("--fast-brake", action="store_true", help="Compare brief corner braking in --fast")
    p.add_argument("--memory", action="store_true", help="Reuse the first visual lap in a three-lap race")
    p.add_argument("--memory-pace", action="store_true",
                   help="Also cap pace with the remembered first lap (requires --memory)")
    p.add_argument("--drift", action="store_true", help="Experimental isolated drift requests in --fast")
    p.add_argument("--drift-hold", type=float,
                   help="Maximum drift request in seconds (default: .34; 1.1 reaches the first bonus)")
    p.add_argument("--cruise", type=float, default=PaceConfig.cruise, help="Top pace for --fast in px/s")
    p.add_argument("--trajectory-dir", type=Path, help="Export the visual path after a completed fast lap")
    p.add_argument("--bots", type=int, choices=range(8), default=0,
                   help="Number of opponents in --lap (default: 0)")
    p.add_argument("--no-repulsion", action="store_true",
                   help="Diagnostic: disable the frontal correction in --lap")
    p.add_argument("--world-seconds", type=float, metavar="SECONDS",
                   help=f"Duration after the pulse (default: {STAGE_SECONDS}; 0: no diagnostic time limit)")
    p.add_argument("--hide-marker", type=float, choices=(0., .25, .5, 1.), default=0.,
                   help="Withhold measurements from the filter 2 s into --world")
    args = p.parse_args()
    if args.visual_d3 and args.fast:
        p.error("--visual-d3 and --fast are separate controllers")
    if (args.d3_drift is not None or args.d3_sustained or args.visual_map) and not args.visual_d3:
        p.error("--d3-drift, --d3-sustained and --visual-map require --visual-d3")
    if args.d3_no_countersteer and not args.d3_sustained:
        p.error("--d3-no-countersteer requires --d3-sustained")
    if args.visual_d3:
        args.lap = True
    d3 = (VisualD3Config(drift=args.d3_drift or ("auto" if args.d3_sustained else "off"),
                         traffic=bool(args.bots), sustained=args.d3_sustained,
                         countersteer=not args.d3_no_countersteer, observed_map=args.visual_map)
          if args.visual_d3 else None)
    if (args.fast and not args.lap) or (
        (args.fast_brake or args.trajectory_dir or args.memory or args.memory_pace
         or args.drift or args.drift_hold is not None) and not args.fast
    ):
        p.error("--fast requires --lap; --fast-brake, --memory, --drift and --trajectory-dir require --fast")
    if args.memory and args.drift:
        p.error("--memory and --drift are separate experiments")
    if args.memory_pace and not args.memory:
        p.error("--memory-pace requires --memory")
    if args.drift_hold is not None and not args.drift:
        p.error("--drift-hold requires --drift")
    if not isfinite(args.cruise) or not 5 <= args.cruise <= 16:
        p.error("--cruise must be in [5, 16] px/s")
    drift_hold = .34 if args.drift_hold is None else args.drift_hold
    if not isfinite(drift_hold) or not .1 <= drift_hold <= 1.2:
        p.error("--drift-hold must be in [.1, 1.2] s")
    laps = args.laps or (3 if args.memory else 1)
    if args.memory and laps != 3:
        p.error("--memory currently requires the 3-lap HUD")
    pace = PaceConfig(cruise=args.cruise, allow_brake=args.fast_brake, memory=args.memory,
                      memory_pace=args.memory_pace, drift=args.drift, drift_hold=drift_hold)
    if args.bots and (not args.lap or args.solo):
        p.error("--bots requires --lap without --solo")
    if args.lap:
        args.world = True
    elif args.no_repulsion:
        p.error("--no-repulsion requires --lap")
    if args.hide_marker and not args.world:
        p.error("--hide-marker requires --world")
    if args.world_seconds is not None and (
        not args.world or not isfinite(args.world_seconds) or args.world_seconds < 0
    ):
        p.error("--world-seconds requires --world and a finite duration >= 0")
    if args.world:
        args.pulse = True
    num_karts = 1 + args.bots if args.lap else 1 if args.solo or args.world else 8
    slot = num_karts-1 if args.slot is None else args.slot
    if slot >= num_karts:
        p.error(f"--slot must be between 0 and {num_karts-1} for this race")
    rear = list(templates(root / "sin_fondo"))
    # Read the same settings as the batch probe without starting a second engine.
    from stk_agent.config import RaceSettings
    s = RaceSettings(track=args.track, kart="tux", num_karts=num_karts, seed=42,
                     laps=laps if args.lap else 3)
    default_duration = 0 if args.lap else STAGE_SECONDS
    world_seconds = default_duration if args.world_seconds is None else args.world_seconds
    world_limit = max(1, round(world_seconds*s.policy_hz)) if world_seconds else None
    search_from = SEARCH_FROM_SECONDS * s.policy_hz
    pygame.init()
    screen = pygame.display.set_mode((960, 720 if args.fast or d3 else 580))
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    saved = {k: os.environ.pop(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")
             if k in os.environ}
    try:
        engine = Engine(s)
    finally:
        os.environ.update(saved)
    try:
        for index, kart in enumerate(args.karts, 1):
            settings = settings_with_difficulty(
                s, args.difficulty, kart=kart, seed=args.seed+index-1,
            )
            engine.reset([Participant("ego", slot, kart=kart)], settings=settings)
            if args.lap:
                print(f"Parrilla {index}: {kart} contra {num_karts-1} bots d{args.difficulty}, "
                      f"slot {slot}, semilla {settings.seed}", flush=True)
            history, names = [], []
            samples = deque(maxlen=48)
            fusion = new_map_memory(d3, icons)
            race_start = None
            finished = False
            marker, mask, quality = None, None, None
            pulse, pulse_result = None, None
            drive, world_trace, hidden = None, deque(maxlen=30*s.policy_hz), False
            world_status = None
            tick = 0
            while True:
                events = pygame.event.get()
                if any(e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE)
                       for e in events):
                    return
                if (finished or drive is not None) and any(
                    e.type == pygame.KEYDOWN and e.key == pygame.K_RETURN for e in events
                ):
                    break
                if not finished:
                    if drive:
                        gas, steer = drive.action()
                        action = Action(acceleration=gas, steer=steer,
                                        brake=bool((args.fast or d3) and drive.brake),
                                        drift=bool((args.fast or d3) and drive.drift),
                                        rescue=bool(d3 and drive.rescue))
                    else:
                        action = Action(acceleration=GAS) if pulse is not None else Action()
                    engine.step({"ego": action}, render=False)
                    snap = engine.step({"ego": action}, render=True)
                    rgb = snap["rgb"]["ego"]
                    assert rgb.shape == (360, 640, 3)
                    frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
                    hud = crop_hud(frame)
                    if drive:
                        duration = int(args.hide_marker*s.policy_hz+.5)
                        hidden = 2*s.policy_hz <= drive.steps < 2*s.policy_hz+duration
                        if args.lap:
                            drive.observe(hud, gas, steer, hide=hidden, frame=frame)
                        else:
                            drive.observe(hud, gas, steer, hide=hidden)
                        m = drive.motion
                        marker = tuple(m.sensor) if m.sensor is not None else None
                        world_trace.append(tuple(m.x[:2]))
                        mask = drive.map.mask * 255
                        lap_done = args.lap and bool(snap["state"]["karts"][slot]["has_finished_race"])
                        finished = lap_done or (world_limit is not None and drive.steps >= world_limit
                                                or not snap["running"])
                        if finished:
                            if lap_done:
                                finish_time = snap["state"]["karts"][slot]["finish_time"]
                                label = "Carrera" if laps > 1 else "Vuelta"
                                world_status = f"{label} completada: {finish_time:.2f} s"
                                print(f"Prueba {index}: {world_status}", flush=True)
                                if args.memory:
                                    print(f"Prueba {index}: memoria {len(drive.memory.points) if drive.memory else 0} nodos, "
                                          f"usos {drive.memory_uses}/{drive.memory_checks}, "
                                          f"lecturas HUD {drive.lap_reads}/{drive.lap_attempts}", flush=True)
                                if args.drift:
                                    print(f"Prueba {index}: derrape {drive.drift_trial.bouts} bouts, "
                                          f"estado {drive.drift_trial.state}", flush=True)
                                if args.trajectory_dir:
                                    try:
                                        path = save_trajectory(args.trajectory_dir, drive, args.track, kart,
                                                               settings.seed, args.fast_brake)
                                        print(f"Trayectoria visual: {path}", flush=True)
                                    except FileExistsError as exc:
                                        print(f"Trayectoria no sobrescrita: {exc.filename}", flush=True)
                            print(f"Prueba {index}: mini world model, {drive.steps=} "
                                  f"{drive.calibration.updates=} {drive.map.added=}", flush=True)
                    elif args.pulse:
                        if pulse is None:
                            _, name, candidate, ocr_ms = observe_start(rgb, tick, icons, rear, names, history)
                            history = history[-5:]
                            if candidate is not None:
                                marker = candidate
                                start_xz = ego_xz(snap, slot)
                                pulse_type = VisualD3Pulse if d3 else StraightPulse
                                pulse = pulse_type(icons, name, marker, ocr_ms, s.policy_hz)
                            finished = not snap["running"]
                        else:
                            finished = pulse.observe(rgb, hud) or not snap["running"]
                            marker = pulse.marker if not pulse.misses else None
                            if finished:
                                pulse_result = calibration_result(pulse, start_xz, ego_xz(snap, slot))
                                if args.world and snap["running"]:
                                    if d3:
                                        drive = make_visual_d3_driver(
                                            pulse, samples, icons, s.policy_hz, not args.no_repulsion, d3, fusion,
                                        )
                                    elif args.fast:
                                        drive = make_fast_driver(
                                            pulse, samples, icons, s.policy_hz, not args.no_repulsion, pace,
                                        )
                                    elif args.lap:
                                        drive = make_lap_driver(
                                            pulse, samples, icons, s.policy_hz, not args.no_repulsion,
                                        )
                                    else:
                                        drive = make_driver(pulse, samples, icons, s.policy_hz)
                                    finished = drive is None
                                    if not drive:
                                        world_status = "No se inicializó el modelo; no se continúa."
                                else:
                                    print(f"Prueba {index}: {name=}, {pulse_result}", flush=True)
                    else:
                        if 15 <= tick < 45 and tick % 3 == 0:
                            names.append(min((float(v[0, 0]), n) for n, v in
                                             scores(frame[125:315, 230:410], rear))[1])
                        name = max(set(names), key=names.count) if names else None
                        if race_start is None and snap["state"]["phase"] in (
                            "GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"
                        ):
                            race_start = tick
                        elapsed = 0 if race_start is None else tick - race_start
                        if name and elapsed >= search_from and (elapsed - search_from) % 3 == 0:
                            history.append(icons.score(hud, name))
                            history = history[-12:]
                            marker, quality = icons.locate(history)
                        finished = marker is not None or not snap["running"]
                        if finished:
                            print(f"Prueba {index}: espera={elapsed/s.policy_hz:.2f}s, "
                                  f"{name=}, {marker=}, {quality=}", flush=True)
                    if tick % 6 == 0 and not drive:
                        samples.append(hud.copy())
                        if fusion is not None:
                            fusion.observe(hud, marker)
                    if not drive and (tick % 15 == 0 or finished):
                        mask = track_mask(samples, marker)
                    tick += 1
                screen.fill((20, 20, 20))
                screen.blit(pygame.surfarray.make_surface(rgb.swapaxes(0, 1)), (0, 0))
                zoom = pygame.surfarray.make_surface(hud[..., ::-1].swapaxes(0, 1))
                screen.blit(pygame.transform.scale(zoom, (298, 296)), (660, 40))
                def zoom_xy(xy):
                    return (round(660+2*xy[0]), round(40+2*xy[1]))

                if marker:
                    pygame.draw.circle(screen, "lime", zoom_xy(marker), 17, 2)
                if pulse and not drive:
                    fit = pulse.fit()
                    if fit:
                        a, b = fit["line_start"], fit["line_end"]
                        pygame.draw.line(screen, "yellow", zoom_xy(a), zoom_xy(b), 2)
                        tip = b + fit["velocity_px_s"] * .75
                        pygame.draw.line(screen, "magenta", zoom_xy(b), zoom_xy(tip), 3)
                        pygame.draw.circle(screen, "magenta", zoom_xy(tip), 3)
                    for _, x, y in pulse.points:
                        pygame.draw.circle(screen, "cyan", zoom_xy((x, y)), 2)
                if drive:
                    m = drive.motion
                    if len(world_trace) >= 2:
                        pygame.draw.lines(screen, "yellow", False, list(map(zoom_xy, world_trace)), 2)
                    pygame.draw.circle(screen, "magenta", zoom_xy(m.predicted), 4, 1)
                    pygame.draw.circle(screen, "cyan", zoom_xy(m.x[:2]), 3)
                    pygame.draw.circle(screen, "cyan", zoom_xy(m.x[:2]), max(6, round(4*m.sigma)), 1)
                    if drive.goal is not None:
                        pygame.draw.line(screen, "white", zoom_xy(m.x[:2]), zoom_xy(drive.goal), 1)
                        pygame.draw.circle(screen, "white", zoom_xy(drive.goal), 4, 1)
                    if (args.fast or d3) and drive.profile is not None and len(drive.profile) > 1:
                        pygame.draw.lines(screen, "orange", False, list(map(zoom_xy, drive.profile)), 1)
                    if d3 and drive.selected is not None and drive.selected.predicted is not None:
                        pygame.draw.lines(screen, "deepskyblue", False,
                                          list(map(zoom_xy, drive.selected.predicted)), 2)
                    if args.fast and drive.memory is not None:
                        pygame.draw.lines(screen, (0, 110, 0), True,
                                          list(map(zoom_xy, drive.memory.points)), 1)
                    if args.fast and drive.memory_preview is not None:
                        pygame.draw.lines(screen, "green", False,
                                          list(map(zoom_xy, drive.memory_preview)), 2)
                if mask is not None or fusion is not None:
                    mask_view = fusion.palette() if fusion is not None else np.repeat(mask[..., None], 3, axis=2)
                    screen.blit(pygame.surfarray.make_surface(mask_view.swapaxes(0, 1)), (660, 380))
                legend = "Mapa visual · evidencia" if fusion is not None else "Mascara de pista (experimental)"
                screen.blit(font.render(legend, True, "white"), (660, 355))
                if fusion is not None:
                    screen.blit(font.render("Blanco: cinta | morado: tapado", True, "white"), (660, 535))
                    screen.blit(font.render("Ocre: evidencia sin confirmar", True, "white"), (660, 557))
                    screen.blit(font.render(f"+{fusion.added} / −{fusion.removed} px", True, "white"), (660, 579))
                lines = [
                    f"Prueba {index}: {args.track} | kart detectado: {name or 'buscando'}",
                    f"Marcador: ({marker[0]+X0}, {marker[1]+Y0}) en el RGB original." if marker
                    else "Simulación terminada sin marcador" if finished
                    else "Mandos neutros: esperando una coincidencia fiable.",
                    "Enter: siguiente prueba | Esc: salir" if finished else "Motor a 640x360; minimapa ampliado 2x.",
                ]
                if pulse and not drive:
                    elapsed_label = f"{pulse.elapsed_ms} ms" if pulse.elapsed_ms is not None else "sin lectura"
                    phase = "Congelado" if finished else "Avance recto"
                    lines[1] = f"{phase} | reloj inicial: {pulse.start_ms} ms | transcurrido: {elapsed_label}"
                    lines.append("Cian: observaciones | amarillo: recta | magenta: velocidad")
                    if pulse_result is not None:
                        distance = pulse_result.get("distance_px")
                        scale = pulse_result["measured_px_per_m"]
                        if scale is not None:
                            lines.append(f"{distance:.1f} px en {pulse_result['native_horizontal_m']:.2f} m:"
                                         f" {scale:.3f} px/m (calibración de laboratorio)")
                            lines.append(f"Final RGB: {pulse_result['end_rgb_px']} | "
                                         f"Velocidad final: {pulse_result['speed_px_s']:.1f} px/s")
                        else:
                            lines.append("Sin estimación fiable de escala.")
                if world_status:
                    lines[1] = world_status
                if drive:
                    lost = " | SENSOR OCULTO" if hidden else ""
                    status = world_status or ("Congelado" if finished else drive.reason)
                    lines[1] = f"{status}{lost} | {drive.steps*drive.dt:.2f} s | sigma: {m.sigma:.2f} px"
                    lines[2] = "Enter: siguiente prueba | Esc: salir"
                    lines.append("Verde: sensor | magenta: predicción | cian: corregido")
                    lines.append("Amarillo: recorrido estimado | blanco: objetivo")
                    lines.append(f"Gas {action.acceleration:.2f}, giro {action.steer:+.2f}"
                                 f" | ganancia {m.gain:.2f} px/s²"
                                 f" | trazado +{drive.map.added} px")
                    if args.lap:
                        lines.append(f"Repulsión frontal: {drive.front.force:+.2f}"
                                     if drive.front.center is not None else "Repulsión frontal: sin evidencia")
                        if drive.front.center is not None:
                            pygame.draw.circle(screen, "orange", (round(drive.front.center), 157), 5, 2)
                    if d3:
                        speed = f"{drive.gauge:.1f}" if drive.gauge is not None else "?"
                        scale = drive.scale.value
                        target = f"{drive.target_speed/scale:.1f}" if scale else "?"
                        preview = (f"simulación en celeste | {drive.selected.reason}"
                                   if drive.selected and drive.selected.predicted is not None
                                   else f"objetivo {target} m/s")
                        lines.append(f"Visual d3 | velocímetro {speed} m/s | {preview}")
                        mode = drive.selected.drift if drive.selected else "—"
                        lines.append(f"Maniobra {mode} | derrape {drive.drift_trial.state} | "
                                     f"solicitudes {drive.drift_trial.bouts}")
                        if drive.selected:
                            lines.append(drive.selected.drift_reason)
                        if d3.sustained and (drive.drift or drive.drift_trial.release_reason):
                            skid = drive.drift_trial
                            if drive.drift:
                                side = "der." if skid.side > 0 else "izq."
                                lines.append(f"Lado {side} | volante {steer:+.2f} | giro físico {skid.turn:+.2f}"
                                             f" | {skid.age:.2f}/{skid.target_hold:.2f} s")
                            else:
                                lines.append(skid.release_reason)
                    if args.fast:
                        hud_speed = f"{drive.gauge:.1f} m/s" if drive.gauge is not None else "sin lectura"
                        lines.append(f"Velocímetro {hud_speed} | objetivo {drive.target_speed:.1f} px/s"
                                     f" | freno: {'sí' if action.brake else 'no'}"
                                     f" | derrape: {'sí' if action.drift else 'no'}")
                        scale = drive.scale.value
                        lines.append(f"Escala visual: {scale:.3f} px/m" if scale is not None
                                     else "Escala visual: calibrando")
                        if args.memory:
                            nodes = len(drive.memory.points) if drive.memory else 0
                            lines.append(f"Memoria: {nodes} nodos | usos {drive.memory_uses}/{drive.memory_checks}"
                                         f" | HUD {drive.lap_reads}/{drive.lap_attempts}")
                        if args.drift:
                            lines.append(f"Derrape: {drive.drift_trial.state} | "
                                         f"bouts {drive.drift_trial.bouts} | {drive.drift_trial.age:.2f} s")
                for j, text in enumerate(lines):
                    screen.blit(font.render(text, True, "white"), (16, 360+27*j))
                pygame.display.flip()
                clock.tick(s.policy_hz)
    finally:
        engine.close()
        pygame.quit()


if __name__ == "__main__":
    main()
