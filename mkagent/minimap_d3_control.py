"""Actuator constraints of PySTKAction and skid release hysteresis."""
from math import copysign

import numpy as np


def skid_turn(side, command):
    """The motor remaps steering using its latched side, not the input sign."""
    return .50*side + .30*command


def skid_command(normalized_turn, side=0, countersteer=True):
    """Encode a target turn, respecting the sign constraint only on entry."""
    direction = side or copysign(1., normalized_turn)
    demand = direction*normalized_turn
    low = .20 if side and countersteer else .50
    if not low-1e-8 <= demand <= .80+1e-8:
        return None
    raw = np.clip((demand-.50)/.30, -1., 1.)
    if not side or not countersteer:
        raw = max(.01, raw)
    return float(direction*raw)


class DriftController:
    def __init__(self, dt, persistent=False, countersteer=True):
        self.dt = dt
        self.persistent = persistent
        self.countersteer = countersteer
        self.reset()

    def reset(self):
        self.state = "normal"
        self.age = self.cooldown = 0.
        self.side = 0
        self.bouts = 0
        self.turn = 0.
        self.release_left = 0.
        self.target_hold = 0.
        self.release_reason = ""

    def step(self, desired, mode, valid, hold=0., reason=""):
        self.release_left = max(0., self.release_left-self.dt)
        active = self.state == "derrape"
        latched = self.side if self.persistent and active else 0
        command = (skid_command(desired, latched, self.countersteer)
                   if mode != "normal" and valid else None)
        if active and (command is None or (not latched and np.sign(command) != self.side)):
            self.state = "soltar"
            self.release_left = min(self.age, .7)
            self.cooldown = max(.30, self.release_left)
            self.release_reason = reason or ("giro no ejecutable" if valid else "sensor / velocidad")
            self.target_hold = 0.
            return desired, False
        if self.cooldown > 0:
            self.state = "asentar"
            self.cooldown = max(0., self.cooldown-self.dt)
            return desired, False
        if command is None:
            self.state = "normal"
            self.age = 0.
            return desired, False
        if self.state != "derrape":
            self.side = int(np.sign(command))
            self.age = 0.
            self.bouts += 1
            self.release_reason = ""
        self.state = "derrape"
        self.turn = skid_turn(self.side, command)
        self.target_hold = hold
        self.age += self.dt
        return command, True


class RecoveryController:
    """Detect a visually corroborated stall, not a marker outage."""

    def __init__(self, dt):
        self.dt = dt
        self.still = self.cooldown = 0.
        self.origin = None
        self.scene_still = 0.

    def step(self, marker, gauge, scene_change=None):
        self.cooldown = max(0., self.cooldown-self.dt)
        slow = gauge is not None and gauge < 1.8
        if slow and scene_change is not None and scene_change < 1.5:
            self.scene_still += self.dt
        else:
            self.scene_still = 0.
        if self.scene_still >= 3. and self.cooldown == 0.:
            self.still = self.scene_still = 0.
            self.cooldown = 7.
            self.origin = None
            return True
        if marker is None or gauge is None or gauge >= 1.8:
            self.origin = None
            self.still = 0.
            return False
        if self.origin is None or np.linalg.norm(marker-self.origin) > 1.5:
            self.origin = np.asarray(marker).copy()
            self.still = 0.
            return False
        self.still += self.dt
        if self.still >= 2.5 and self.cooldown == 0.:
            self.still, self.cooldown = 0., 7.
            self.scene_still = 0.
            return True
        return False
