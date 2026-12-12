"""Conservative drift experiments for controllers with visual curve previews."""
import numpy as np


def turning_arc(points):
    """Signed bend of the next part of a resampled path (screen XY)."""
    if points is None or len(points) < 9:
        return 0.
    # Compare 3–4 px chords; fine-scale sign changes on the skeleton are noise.
    before, after = points[3]-points[0], points[8]-points[4]
    cross = before[0]*after[1] - before[1]*after[0]
    return float(np.arctan2(cross, before @ after))


class DriftTrial:
    """Prepare → request → settle. No assumption that a request skids.

    The request is bound to the sign of the steering command by the external
    API. The physical skid steering is ``reduce-turn-min/max`` (0.2/0.8 for
    the default kart characteristics), so the effective steer used by the
    motion model differs from the command. A request does not by itself
    prove a physical skid; the lab reads the native skid factor separately.
    """

    def __init__(self, dt, enabled=False, max_age=.34, max_bouts=6):
        self.dt = dt
        self.enabled = enabled
        self.max_age = float(max_age)
        self.max_bouts = max_bouts
        self.bouts = 0
        self.prepared = 0
        self.side = 0.
        self.age = 0.
        self.cooldown = 0.
        self.active = False
        self.effective_steer = 0.
        self.state = "normal"

    def reset_lap(self):
        self.bouts = 0
        self.prepared = 0
        self.age = 0.
        self.cooldown = 0.
        self.active = False
        self.state = "normal"

    def step(self, steer, speed, bend, valid):
        self.effective_steer = steer
        if not self.enabled:
            return steer
        if self.cooldown > 0.:
            self.cooldown = max(0., self.cooldown-self.dt)
            self.state = "estabilizar"
            return steer
        if self.active:
            self.age += self.dt
            if (not valid or speed is None or speed < 10. or steer*self.side < .27
                    or bend*self.side < .10 or self.age >= self.max_age):
                self.active = False
                self.cooldown = .9
                self.state = "soltar"
                self.prepared = 0
                return steer
            self.state = "derrapar"
        else:
            side = np.sign(bend)
            eligible = (valid and speed is not None and speed >= 10.35 and .31 <= abs(bend) <= 1.1
                        and .37 <= side*steer <= .77 and self.bouts < self.max_bouts)
            if not eligible:
                self.prepared = 0
                self.state = "normal"
                return steer
            self.prepared = self.prepared+1 if self.side == side else 1
            self.side = side
            if self.prepared < 3:
                self.state = "preparar"
                return steer
            self.bouts += 1
            self.active = True
            self.age = 0.
            self.state = "derrapar"
        # The external API binds the skid side to the sign of steer. The
        # physical steering fraction while skidding is .2 + .6*(1+|u|)/2.
        # Keep the requested sign but command a reduced magnitude: the skid
        # state itself supplies the base turn.
        magnitude = float(np.clip((abs(steer)-.5)/.3, .015, .83))
        base = .5+.3*magnitude
        # m_skid_factor grows 1.05 per 60 Hz tick up to 2.5. Use a
        # conservative ramp for the predictor, not for the command.
        ramp = min(1.8, 1.05**(self.age*60))
        self.effective_steer = float(self.side*base*ramp)
        return float(self.side*magnitude)
