"""The DM Control task variants and the source task each one reproduces."""

#: dm_control's own tasks: class -> (domain, dm_control task).
SUITE_TASKS = {
    "DMCHopperStand": ("hopper", "stand"),
    "DMCHumanoidRun": ("humanoid", "run"),
    "DMCHumanoidStand": ("humanoid", "stand"),
    "DMCQuadrupedRun": ("quadruped", "run"),
    "DMCReacherEasy": ("reacher", "easy"),
    "DMCWalkerRun": ("walker", "run"),
    "DMCWalkerStand": ("walker", "stand"),
}

#: dm_control tasks that step as ``suite.load`` does. The Walker and Quadruped classes build the registered model, as
#: DMCWalkerWalk and DMCQuadrupedWalk do, which ``suite.load`` does not reproduce bit for bit; they replay corpora.
SUITE_MODELS = ("DMCHopperStand", "DMCHumanoidRun", "DMCHumanoidStand", "DMCReacherEasy")

#: Goals that stable-worldmodel defines on dm_control models: class -> (domain, stable-worldmodel task).
GOALS = {
    "DMCCheetahRunBackward": ("cheetah", "run-backward"),
    "DMCCheetahStandFront": ("cheetah", "stand-front"),
    "DMCCheetahStandBack": ("cheetah", "stand-back"),
    "DMCCheetahJump": ("cheetah", "jump"),
    "DMCCheetahRunFront": ("cheetah", "run-front"),
    "DMCCheetahRunBack": ("cheetah", "run-back"),
    "DMCCheetahLieDown": ("cheetah", "lie-down"),
    "DMCCheetahLegsUp": ("cheetah", "legs-up"),
    "DMCCheetahFlip": ("cheetah", "flip"),
    "DMCCheetahFlipBackward": ("cheetah", "flip-backward"),
    "DMCWalkerWalkBackward": ("walker", "walk-backward"),
    "DMCWalkerArabesque": ("walker", "arabesque"),
    "DMCWalkerLieDown": ("walker", "lie_down"),
    "DMCWalkerLegsUp": ("walker", "legs_up"),
    "DMCWalkerFlip": ("walker", "flip"),
    "DMCHopperHopBackward": ("hopper", "hop-backward"),
    "DMCHopperFlip": ("hopper", "flip"),
    "DMCHopperFlipBackward": ("hopper", "flip-backward"),
}

#: Every variant: class -> (domain, task of the stable-worldmodel wrapper that runs it).
VARIANTS = {**SUITE_TASKS, **GOALS}

#: The class of each domain that the variants share a model, reset and observation with.
DOMAIN_CLASSES = {
    "cheetah": "DMCCheetahRun",
    "hopper": "DMCHopperHop",
    "humanoid": "DMCHumanoidWalk",
    "quadruped": "DMCQuadrupedWalk",
    "reacher": "DMCReacher",
    "walker": "DMCWalkerWalk",
}

#: Variants in the recorded corpora, one corpus per domain: domain -> classes.
CORPORA = {
    "cheetah": tuple(name for name, (domain, _) in GOALS.items() if domain == "cheetah"),
    "walker": (
        "DMCWalkerStand",
        "DMCWalkerRun",
        *(name for name, (domain, _) in GOALS.items() if domain == "walker"),
    ),
    "hopper": ("DMCHopperStand", *(name for name, (domain, _) in GOALS.items() if domain == "hopper")),
    "quadruped": ("DMCQuadrupedRun",),
}
