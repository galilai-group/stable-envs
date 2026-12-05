"""Task variants of the DM Control domains, and the rewards of the goals that stable-worldmodel defines.

A variant is a simulator key ``"<domain>-<task>"`` that keeps its domain's model, reset, observation and State
fields and changes the task: dm_control's own Humanoid Stand and Run, Quadruped Run, Reacher Easy, Walker Stand and
Run and Hopper Stand, and the Cheetah, Walker and Hopper goals of stable-worldmodel's ``custom_tasks`` (adapted
there from Newt). Each goal reward is written once over the domain's task quantities and a ``tolerance``
function, so dm_control, the CPU batch and MuJoCo Warp evaluate the same expression.
"""

from __future__ import annotations

from functools import cache

INF = float("inf")

#: ``simulator key -> (domain simulator key, task arguments)``.
VARIANTS: dict[str, tuple[str, dict]] = {
    **{
        f"cheetah-{goal}": ("cheetah", {"goal": goal, "move_speed": speed})
        for goal, speed in (
            ("run_backward", 10),
            ("stand_front", 0),
            ("stand_back", 0),
            ("jump", 0),
            ("run_front", 5),
            ("run_back", 5),
            ("lie_down", 0),
            ("legs_up", 0),
            ("flip", 0),
            ("flip_backward", 0),
        )
    },
    "walker-stand": ("walker", {"move_speed": 0}),
    "walker-run": ("walker", {"move_speed": 8}),
    **{
        f"walker-{goal}": ("walker", {"goal": goal, "move_speed": speed})
        for goal, speed in (("walk_backward", 1), ("arabesque", 0), ("lie_down", 0), ("legs_up", 0), ("flip", 0))
    },
    "hopper-stand": ("hopper", {"hopping": False}),
    **{f"hopper-{goal}": ("hopper", {"goal": goal}) for goal in ("hop_backward", "flip", "flip_backward")},
    "humanoid-stand": ("humanoid", {"move_speed": 0}),
    "humanoid-run": ("humanoid", {"move_speed": 10}),
    "quadruped-run": ("quadruped", {"speed": 5}),
    "reacher-easy": ("reacher", {"target_size": 0.05}),
}


def domain_key(key: str) -> str:
    """The simulator key of the domain whose model, reset and State a variant ``key`` keeps."""
    return VARIANTS[key][0] if key in VARIANTS else key


def task_arguments(key: str) -> dict:
    """The task arguments of variant ``key``, empty for a domain key."""
    return dict(VARIANTS[key][1]) if key in VARIANTS else {}


def aliased(table: dict) -> dict:
    """``table`` with each variant mapped to its domain's entry."""
    return {**table, **{key: table[domain] for key, (domain, _) in VARIANTS.items() if domain in table}}


def goal(key: str) -> tuple[str, float] | None:
    """``(goal, move speed)`` of a stable-worldmodel goal variant, or None."""
    args = task_arguments(key)
    return (args["goal"], args.get("move_speed", 0)) if "goal" in args else None


# Cheetah goal constants.
_CHEETAH_JUMP_HEIGHT = 1.2
_CHEETAH_LIE_HEIGHT = 0.25
_CHEETAH_SPIN_SPEED = 8
# Walker goal constants; dm_control's walker._STAND_HEIGHT is 1.2.
_WALKER_STAND_HEIGHT = 1.2
_YOGA_STAND_HEIGHT = 1.0
_YOGA_LIE_DOWN_HEIGHT = 0.08
_YOGA_LEGS_UP_HEIGHT = 1.1
# Hopper goal constants.
_HOPPER_STAND_HEIGHT = 0.6
_HOP_SPEED = 2
_HOPPER_SPIN_SPEED = 5


def _cheetah_stand_one_foot(q, tolerance, foot, speed):
    """``foot`` is the foot that is off the ground."""
    height = tolerance(
        (q["torso_height"] + q[f"{foot}_height"]) / 2,
        bounds=(_CHEETAH_JUMP_HEIGHT, INF),
        margin=_CHEETAH_JUMP_HEIGHT / 2,
    )
    still = tolerance(q["speed"], bounds=(-speed, speed), margin=speed, value_at_margin=0, sigmoid="linear")
    return (5 * height + still) / 6


def _cheetah_run_one_foot(q, tolerance, foot, speed):
    """``foot`` is the foot that is off the ground."""
    torso_up = tolerance(q["torso_height"], bounds=(_CHEETAH_JUMP_HEIGHT, INF), margin=_CHEETAH_JUMP_HEIGHT / 2)
    foot_up = tolerance(q[f"{foot}_height"], bounds=(_CHEETAH_JUMP_HEIGHT, INF), margin=_CHEETAH_JUMP_HEIGHT / 2)
    up = (3 * foot_up + 2 * torso_up) / 5
    if speed == 0:
        return up
    move = tolerance(q["speed"], bounds=(speed, INF), margin=speed, value_at_margin=0, sigmoid="linear")
    return up * (5 * move + 1) / 6


def _cheetah_flip(q, tolerance, speed, sign):
    spin = tolerance(
        sign * q["angmomentum"],
        bounds=(_CHEETAH_SPIN_SPEED, INF),
        margin=_CHEETAH_SPIN_SPEED,
        value_at_margin=0,
        sigmoid="linear",
    )
    move = tolerance(sign * q["speed"], bounds=(speed, INF), margin=speed, value_at_margin=0, sigmoid="linear")
    return (2 * spin + move) / 3


def _cheetah_lie(value, tolerance, margin, **curve):
    return tolerance(value, bounds=(-INF, _CHEETAH_LIE_HEIGHT), margin=margin, **curve)


def cheetah_reward(goal, speed, q, tolerance):
    """The reward of a Cheetah goal.

    ``q`` holds ``speed``, ``torso_height``, ``bfoot_height``, ``ffoot_height`` and ``angmomentum``.
    """
    if goal == "run_backward":
        return tolerance(q["speed"], bounds=(-INF, -speed), margin=speed, value_at_margin=0, sigmoid="linear")
    if goal == "stand_front":
        return _cheetah_stand_one_foot(q, tolerance, "bfoot", speed)
    if goal == "stand_back":
        return _cheetah_stand_one_foot(q, tolerance, "ffoot", speed)
    if goal == "jump":
        front = _cheetah_stand_one_foot(q, tolerance, "bfoot", speed)
        back = _cheetah_stand_one_foot(q, tolerance, "ffoot", speed)
        return (front + back) / 2
    if goal == "run_front":
        return _cheetah_run_one_foot(q, tolerance, "bfoot", speed)
    if goal == "run_back":
        return _cheetah_run_one_foot(q, tolerance, "ffoot", speed)
    if goal == "lie_down":
        linear = dict(value_at_margin=0, sigmoid="linear")
        torso_down = _cheetah_lie(q["torso_height"], tolerance, _CHEETAH_LIE_HEIGHT, **linear)
        feet = (q["ffoot_height"] + q["bfoot_height"]) / 2
        feet_down = _cheetah_lie(feet, tolerance, _CHEETAH_LIE_HEIGHT, **linear)
        return (3 * torso_down + feet_down) / 4
    if goal == "legs_up":
        torso_down = _cheetah_lie(q["torso_height"], tolerance, _CHEETAH_LIE_HEIGHT / 2)
        get_up = _cheetah_run_one_foot(q, tolerance, "bfoot", speed)
        return (5 * torso_down + get_up) / 6
    if goal == "flip":
        return _cheetah_flip(q, tolerance, speed, 1.0)
    if goal == "flip_backward":
        return _cheetah_flip(q, tolerance, speed, -1.0)
    raise ValueError(f"Unknown Cheetah goal {goal!r}")


def _walker_down(value, tolerance):
    return tolerance(value, bounds=(-INF, _YOGA_LIE_DOWN_HEIGHT), margin=_YOGA_LIE_DOWN_HEIGHT / 2)


def _walker_up(value, tolerance, height):
    return tolerance(value, bounds=(height, INF), margin=height / 2)


def walker_reward(goal, speed, q, tolerance):
    """The reward of a Walker goal.

    ``q`` holds ``speed`` (the horizontal velocity), ``torso_height``, ``torso_upright`` and the heights of the
    feet and thighs.
    """
    thighs = (q["left_thigh_height"] + q["right_thigh_height"]) / 2
    feet = (q["left_foot_height"] + q["right_foot_height"]) / 2
    if goal == "walk_backward":
        standing = _walker_up(q["torso_height"], tolerance, _WALKER_STAND_HEIGHT)
        upright = (1 + q["torso_upright"]) / 2
        stand = (3 * standing + upright) / 4
        if speed == 0:
            return stand
        move = tolerance(q["speed"], bounds=(-INF, -speed), margin=speed / 2, value_at_margin=0.5, sigmoid="linear")
        return stand * (5 * move + 1) / 6
    upside_down = (1 - q["torso_upright"]) / 2
    if goal == "arabesque":
        standing = _walker_up(q["torso_height"], tolerance, _YOGA_STAND_HEIGHT)
        left_foot_down = tolerance(
            q["left_foot_height"], bounds=(-INF, _YOGA_LIE_DOWN_HEIGHT), margin=_YOGA_STAND_HEIGHT / 2
        )
        right_foot_up = _walker_up(q["right_foot_height"], tolerance, _YOGA_STAND_HEIGHT)
        return (3 * standing + left_foot_down + right_foot_up + upside_down) / 6
    if goal == "lie_down":
        torso_down = _walker_down(q["torso_height"], tolerance)
        return (3 * torso_down + _walker_down(thighs, tolerance) + upside_down) / 5
    if goal == "legs_up":
        torso_down = _walker_down(q["torso_height"], tolerance)
        legs_up = _walker_up(feet, tolerance, _YOGA_LEGS_UP_HEIGHT)
        return (3 * torso_down + 2 * legs_up + _walker_down(thighs, tolerance) + upside_down) / 7
    if goal == "flip":
        thigh_up = _walker_up(thighs, tolerance, _YOGA_STAND_HEIGHT)
        legs_up = _walker_up(feet, tolerance, _YOGA_LEGS_UP_HEIGHT)
        flipped = (3 * legs_up + 2 * thigh_up) / 5
        if speed == 0:
            return flipped
        bounds = (speed, INF) if speed > 0 else (-INF, speed)
        move = tolerance(q["speed"], bounds=bounds, margin=abs(speed) / 2, value_at_margin=0.5, sigmoid="linear")
        return flipped * (5 * move + 1) / 6
    raise ValueError(f"Unknown Walker goal {goal!r}")


def hopper_reward(goal, speed, q, tolerance):
    """The reward of a Hopper goal from ``height`` (torso over foot), ``speed`` and ``angmomentum``."""
    if goal == "hop_backward":
        standing = tolerance(q["height"], (_HOPPER_STAND_HEIGHT, 2))
        hopping = tolerance(
            q["speed"], bounds=(-INF, -_HOP_SPEED / 2), margin=_HOP_SPEED / 4, value_at_margin=0.5, sigmoid="linear"
        )
        return standing * hopping
    if goal in ("flip", "flip_backward"):
        sign = 1.0 if goal == "flip" else -1.0
        return tolerance(
            sign * q["angmomentum"],
            bounds=(_HOPPER_SPIN_SPEED, INF),
            margin=_HOPPER_SPIN_SPEED / 2,
            value_at_margin=0,
            sigmoid="linear",
        )
    raise ValueError(f"Unknown Hopper goal {goal!r}")


GOAL_REWARDS = {"cheetah": cheetah_reward, "walker": walker_reward, "hopper": hopper_reward}


def goal_reward(key, q, tolerance):
    """The reward of goal variant ``key`` from its domain's task quantities ``q``."""
    name, speed = goal(key)
    return GOAL_REWARDS[domain_key(key)](name, speed, q, tolerance)


def quantities(domain, physics):
    """The task quantities of a Cheetah, Walker or Hopper dm_control ``physics``, read as the goals read them."""
    z = lambda body: physics.named.data.xpos[body, "z"]
    if domain == "cheetah":
        return {
            "speed": physics.speed(),
            "torso_height": z("torso"),
            "bfoot_height": z("bfoot"),
            "ffoot_height": z("ffoot"),
            "angmomentum": physics.named.data.subtree_angmom["torso"][1],
        }
    if domain == "walker":
        return {
            "speed": physics.horizontal_velocity(),
            "torso_height": physics.torso_height(),
            "torso_upright": physics.torso_upright(),
            **{f"{body}_height": z(body) for body in ("left_foot", "right_foot", "left_thigh", "right_thigh")},
        }
    return {
        "speed": physics.speed(),
        "height": physics.height(),
        "angmomentum": physics.named.data.subtree_angmom["torso"][1],
    }


@cache
def _goal_types():
    """dm_control task classes whose reward is a goal; reset and observation are their domain's."""
    from dm_control.suite import cheetah, hopper, walker
    from dm_control.utils import rewards

    class _Goal:
        def get_reward(self, physics):
            return goal_reward(self._key, quantities(domain_key(self._key), physics), rewards.tolerance)

    class CheetahGoal(_Goal, cheetah.Cheetah):
        def __init__(self, key, random=None):
            super().__init__(random)
            self._key = key

    class WalkerGoal(_Goal, walker.PlanarWalker):
        def __init__(self, key, random=None):
            super().__init__(goal(key)[1], random)
            self._key = key

    class HopperGoal(_Goal, hopper.Hopper):
        def __init__(self, key, random=None):
            super().__init__(False, random)
            self._key = key

    return {"cheetah": CheetahGoal, "walker": WalkerGoal, "hopper": HopperGoal}


def make_task(key, random):
    """The dm_control task of Cheetah, Walker or Hopper simulator ``key``, a domain or one of its variants."""
    from dm_control.suite import cheetah, hopper, walker

    domain = domain_key(key)
    if goal(key) is not None:
        return _goal_types()[domain](key, random=random)
    args = task_arguments(key)
    if domain == "cheetah":
        return cheetah.Cheetah(random=random)
    if domain == "hopper":
        return hopper.Hopper(hopping=args.get("hopping", True), random=random)
    if domain == "walker":
        return walker.PlanarWalker(move_speed=args.get("move_speed", 1), random=random)
    raise ValueError(f"Unsupported continuation simulator {key!r}")
