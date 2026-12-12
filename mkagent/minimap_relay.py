"""RGB-only handoff between VisualD3 and the resident @2170 student."""
import importlib.util
from copy import copy
from pathlib import Path
import sys

import numpy as np

from .features import index_to_prev, native_to_index
from .minimap_d3 import VisualD3Agent, pose_uncertain
from .minimap_rolling_start import RollingStart


FAST_D3 = dict(observed_map=True, traffic=True, drift="auto", sustained=True,
               countersteer=False, speed_limit=None)


def assess(drive, diagnostics=None):
    """Return (immediate failure, eligible for handback, explanation)."""
    route, plan = drive.preview, drive.selected
    if not drive.scale.value:
        return True, False, "escala aun sin calibrar"
    if pose_uncertain(drive.motion, drive.prediction_sigma_px):
        return True, False, "incertidumbre de posicion alta"
    scale = drive.scale.value
    speed = drive.gauge if drive.gauge is not None else drive.motion.x[3]/scale
    # Never replace a deliberate traffic yield with a blind throttle.
    if drive.traffic_cap <= max(5., speed) or (plan and plan.reason == "rival delante"):
        return False, False, "ceder al tráfico"
    if route is None or plan is None:
        return True, False, "sin arco validado"
    anchor = int(np.argmin(np.linalg.norm(route.xy-drive.motion.x[:2], axis=1)))
    remaining = float(route.s[-1]-route.s[anchor])/scale
    stopping = speed**2/(2*drive.dynamics.brake_m_s2)+.45*speed
    near_cut = route.end != "horizon" and remaining <= max(8., stopping+3.)
    if diagnostics is not None:
        diagnostics.update(end=route.end, remaining=remaining, required=max(8., stopping+3.),
                           speed=speed, gas=plan.gas)
    if near_cut:
        return True, False, "ruta incierta dentro de la distancia de decisión"
    if speed < 2. and not plan.gas:
        return True, False, "plan sin avance a baja velocidad"
    checks = {
        "marcador": drive.motion.sensor is not None and drive.motion.missing < .10,
        "sigma < 0.85": drive.motion.sigma < .85,
        "distancia de ruta": remaining >= max(8., stopping+3.),
        "velocimetro": drive.gauge is not None,
        "avance": plan.gas > 0. or speed >= 2.,
    }
    trustworthy = all(checks.values())
    if diagnostics is not None:
        diagnostics["blocked"] = [name for name, passed in checks.items() if not passed]
    reason = "arco válido" if drive.motion.sensor is not None else "ruta válida por predicción"
    return False, trustworthy, reason


class RelayGate:
    def __init__(self, confirm=8):
        self.confirm = confirm
        self.reset()

    def reset(self):
        self.neural = False
        self.good = 0
        self.heading = None

    def step(self, failed, trustworthy, heading=None):
        coherent = (heading is not None and (self.heading is None or
                    float(np.dot(heading, self.heading)) >= .85))
        self.heading = heading if trustworthy else None
        if failed:
            self.neural, self.good = True, 0
        elif self.neural:
            self.good = self.good+1 if trustworthy and coherent else 0
            if self.good >= self.confirm:
                self.neural, self.good = False, 0
        return self.neural


class Agent:
    """The two policies run on every RGB frame; only one action is executed."""

    def __init__(self, config):
        root = Path(__file__).resolve().parents[1]
        champion = Path(config.get("champion_dir", root/"submission")).resolve()
        spec = importlib.util.spec_from_file_location("relay_student", champion/"agent.py")
        module = importlib.util.module_from_spec(spec)
        # The submission adapter prepends its own bundled mkagent directory.
        # Don't let that shadow the project package in a spawned simulator.
        original_path = sys.path[:]
        try:
            spec.loader.exec_module(module)
            self.student = module.Agent(dict(checkpoint=str(champion/"weights/student.pt"),
                                             device=config.get("device"), look_back=False))
        finally:
            sys.path[:] = original_path
        settings = FAST_D3 if config.get("fast_d3", True) else dict(
            observed_map=True, traffic=True, drift="off", speed_limit=None)
        # The blackout run stayed on-road at sigma ≈3 px after 0.5 s.
        # Use this as a provisional budget, not a fixed time allowance.
        self.classic = VisualD3Agent(dict(settings, prediction_sigma_px=3.))
        self.neural_start = config.get("neural_start", False)
        self.marker_beam = config.get("marker_beam", False)
        self.moving_reacquisition = config.get("moving_reacquisition", False)
        self.gate = RelayGate(int(config.get("confirm_frames", 8)))
        self.reset()

    def reset(self):
        self.classic.reset()
        self.student.reset()
        self.gate.reset()
        self.mode, self.reason = "classic", "salida clásica"
        self.diagnostics = {}
        self.last_failure = None
        self.startup = RollingStart(self.marker_beam) if self.neural_start else None
        self.moving_recovery = RollingStart(marker_beam=True) if self.moving_reacquisition else None
        self.startup_confirmed = self.startup is None

    def act(self, rgb):
        previous_drive = self.classic.drive
        skid = copy(previous_drive.drift_trial) if previous_drive is not None else None
        countersteer_ticks = previous_drive.countersteer_ticks if previous_drive is not None else 0
        opts = {"rolling_start": self.startup} if self.startup is not None else {}
        moving = self.moving_recovery
        if moving is not None and self.gate.neural:
            opts["moving_recovery"] = moving
        classic = self.classic.act(rgb, external_recovery=True, **opts)
        learned = self.student.act(rgb)
        drive = self.classic.drive
        final = dict(classic, look_back=False)
        self.mode, self.reason = "classic", "salida clásica"
        self.diagnostics = {}
        if drive is None and self.startup is not None:
            self.reason = self.startup.reason
            if self.startup.clock.green:
                self.mode = "neural"
                self.gate.step(True, False)
                final = dict(learned, drift=False, nitro=False, fire=False, look_back=False)
                if final["rescue"]:
                    self.startup.interrupt()
                    final.update(acceleration=0., steer=0., brake=False)
                    self.mode, self.reason = "rescue", "Guardia B durante inicialización"
        if drive is not None:
            failed, good, self.reason = assess(drive, self.diagnostics)
            heading = None
            if good and drive.preview is not None:
                route = drive.preview.xy
                i = int(np.argmin(np.linalg.norm(route-drive.motion.x[:2], axis=1)))
                delta = route[min(i+5, len(route)-1)]-route[i]
                norm = np.linalg.norm(delta)
                if norm > 0:
                    heading = delta/norm
            coherent = (heading is not None and (self.gate.heading is None or
                        float(np.dot(heading, self.gate.heading)) >= .85))
            if failed:
                self.last_failure = self.reason
            if good and not coherent:
                self.diagnostics.setdefault("blocked", []).append("rumbo coherente")
            neural = self.gate.step(failed, good, heading)
            # Before the first confirmed handback, traffic must not turn an
            # unconfirmed classic proposal into an applied action.
            if self.startup is not None and not neural:
                self.startup_confirmed = True
            hold_for_traffic = (self.reason == "ceder al tráfico" and
                                (self.startup is None or self.startup_confirmed))
            if neural and not hold_for_traffic:
                self.mode = "neural"
                final = dict(learned, drift=False, nitro=False, fire=False, look_back=False)
                # Discard the hypothetical skid. If the classic owned an
                # actual skid, model its release under the neural command.
                if skid is not None:
                    drive.drift_trial = skid
                    drive.drift_trial.step(final["steer"], "normal", False, reason="relevo")
                    drive.countersteer_ticks = countersteer_ticks
                drive.crossing_exit = None
            # Shared rescue: never reset the cursor just because a proposal
            # requested rescue. Only the action returned to the engine counts.
            visual_rescue = drive.recovery.step(drive.motion.sensor, drive.gauge, drive.scene_change)
            rescue = not hold_for_traffic and (visual_rescue or (neural and learned["rescue"]))
            final["rescue"] = rescue
            if rescue:
                final.update(acceleration=0., steer=0., brake=False, drift=False)
                drive.after_rescue()
                if moving is not None:
                    moving.interrupt()
                self.gate.step(True, False)
                self.mode, self.reason = "rescue", "atasco visual / Guardia B"
                self.last_failure = self.reason
            # Observe() consumes last gas/steer and these actual brake/skid bits.
            drive.brake, drive.drift, drive.steer = final["brake"], final["drift"], final["steer"]
        self.classic.last = final.copy()
        self.student.prev = index_to_prev(native_to_index(final))
        return final

    def close(self):
        self.classic.close()
        self.student.close()
