"""Regional and global irreversible collapse countdown state for Study 3 v2."""

import math


class CollapseTracker:
    """Track consecutive critical years and permanent crisis damage.

    The first critical episode receives the full base countdown. Each later
    critical-zone entry shortens its duration by ``shortening_per_damage``
    years, down to ``minimum_duration``. Leaving the critical zone clears the
    active countdown but not the permanent-damage count.
    """

    def __init__(self):
        self.collapsed = False
        self.critical = False
        self.countdown_remaining = None
        self.permanent_damage = 0
        self.critical_entries = 0

    def reset(self):
        self.collapsed = False
        self.critical = False
        self.countdown_remaining = None
        self.permanent_damage = 0
        self.critical_entries = 0

    def advance(self, risk, threshold, base_duration=6, minimum_duration=1,
                shortening_per_damage=1, hysteresis=0.0, extra_extreme_step=False,
                extreme=False):
        """Advance one environmental year and return a diagnostic snapshot."""
        risk = float(risk)
        threshold = float(threshold)
        hysteresis = float(hysteresis)
        if not math.isfinite(risk) or not 0 <= risk <= 1:
            raise ValueError("Collapse risk must be finite and in [0, 1]")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Critical threshold must be finite and in [0, 1]")
        if (hysteresis < 0 or hysteresis > threshold
                or (threshold > 0 and hysteresis == threshold)):
            raise ValueError("Hysteresis must be nonnegative and strictly below a positive threshold")
        if type(base_duration) is not int or base_duration <= 0:
            raise ValueError("base_duration must be a positive integer")
        if type(minimum_duration) is not int or not 1 <= minimum_duration <= base_duration:
            raise ValueError("minimum_duration must be between one and base_duration")
        if type(shortening_per_damage) is not int or shortening_per_damage < 0:
            raise ValueError("shortening_per_damage must be a nonnegative integer")
        if type(extra_extreme_step) is not bool or type(extreme) is not bool:
            raise TypeError("extreme countdown flags must be Boolean")

        if self.collapsed:
            return self.snapshot()

        leave_threshold = threshold - hysteresis
        is_critical = risk >= leave_threshold if self.critical else risk >= threshold
        if not is_critical:
            self.critical = False
            self.countdown_remaining = None
            return self.snapshot()

        if not self.critical:
            self.critical_entries += 1
            self.permanent_damage += 1
            self.countdown_remaining = max(
                minimum_duration,
                base_duration - shortening_per_damage * (self.permanent_damage - 1),
            )
        self.critical = True
        decrement = 1 + int(extra_extreme_step and extreme)
        self.countdown_remaining = max(0, self.countdown_remaining - decrement)
        if self.countdown_remaining == 0:
            self.collapsed = True
        return self.snapshot()

    def snapshot(self):
        return {
            "collapsed": self.collapsed,
            "critical": self.critical,
            "countdown_remaining": self.countdown_remaining,
            "permanent_damage": self.permanent_damage,
            "critical_entries": self.critical_entries,
        }

