"""Create immutable reference-only corpora for the DM Control task variants that stable-worldmodel runs.

One corpus per domain: every task of the domain runs the same actions from the same seed. The tasks differ only in
the reward, so the corpus stores the State and outputs once and the reward, score and cumulative reward per task.
"""

import importlib.metadata
import json
import subprocess
from functools import partial
from pathlib import Path

import numpy as np

from scripts.testing._oracle import add_outputs, refuse_overwrite, save, versions, write_manifest
from stable_envs._core.state_schema import unfold
from tests.helpers.reference.dmc_semantics import WRAPPERS, DMCReference
from tests.helpers.reference.dmc_tasks import CORPORA, VARIANTS
from tests.helpers.reference.saved import SWM_PIN

ROOT = Path("tests/fixtures/semantics/dmc_goals")
BATCH, STEPS, ACTION_SEED = 2, 200, 4021
#: Corpus arrays that differ between the tasks of a domain.
PER_TASK = ("output/reward", "output/score", "state/task/cumulative_reward")


def _commit():
    """The installed stable-worldmodel commit, from its git checkout or its install record."""
    import stable_worldmodel

    source = Path(stable_worldmodel.__file__).resolve().parents[1]
    if (source / ".git").exists():
        assert not subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--"], text=True)
        return subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    record = json.loads(importlib.metadata.distribution("stable-worldmodel").read_text("direct_url.json"))
    return record["vcs_info"]["commit_id"]


def _rollout(ref, domain):
    """Reset ``ref`` with seed 17, step it through the corpus actions and return the outcomes and stacked State.

    A Hopper corpus first starts each environment upright and moving backward at 3 m/s: random actions make the
    Hopper fall at once, so its Stand and HopBackward rewards would stay 0 from a reset.
    """
    initial = ref.reset(seed=17)
    if domain == "hopper":
        initial["qpos"].zero_()
        initial["qvel"].zero_()
        initial["qvel"][:, 0] = -3.0
        ref.set_state(initial)
        initial = ref.get_state()
    actions = np.random.default_rng(ACTION_SEED).uniform(-1, 1, (STEPS, BATCH, ref.action_dim))
    outcomes = [ref.step(action) for action in actions]
    values = {"actions": actions}
    fields = [unfold(initial), *(unfold(outcome["state"]) for outcome in outcomes)]
    for key in fields[0].keys(True, True):
        values[f"state/{'/'.join(key) if isinstance(key, tuple) else key}"] = np.stack(
            [state[key].numpy() for state in fields]
        )
    return outcomes, values


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    paths = {domain: ROOT / f"{domain}_swm_{SWM_PIN[:7]}_mujoco317.npz" for domain in CORPORA}
    refuse_overwrite(paths.values(), ROOT / "manifest.json")
    commit = _commit()
    assert commit == SWM_PIN, (commit, SWM_PIN)
    assert importlib.metadata.version("mujoco") == "3.17.0"
    manifest = {
        "reference_commit": commit,
        "seed": 17,
        "batch": BATCH,
        "steps": STEPS,
        "generator": "scripts/testing/freeze_dmc_goal_oracle.py",
        "versions": versions(("numpy", "mujoco", "dm-control", "stable-worldmodel")),
        "source": "Pinned stable-worldmodel wrappers with each task; independent of the candidate adapter",
        "domains": {},
    }
    for domain, names in CORPORA.items():
        module = importlib.import_module(f"stable_worldmodel.envs.dmcontrol.{domain}")
        wrapper = getattr(module, WRAPPERS[domain] + "DMControlWrapper")
        shared, tasks = None, {}
        for name in names:
            task = VARIANTS[name][1]
            ref = DMCReference(domain, BATCH, wrapper=partial(wrapper, task=task))
            try:
                outcomes, values = _rollout(ref, domain)
                add_outputs(values, outcomes)
            finally:
                ref.close()
            tasks[task] = {key: values.pop(key) for key in PER_TASK}
            if shared is None:
                shared = values
            else:
                assert shared.keys() == values.keys(), (domain, task)
                for key, value in values.items():
                    np.testing.assert_array_equal(value, shared[key], err_msg=f"{domain} {task} {key}")
        for task, values in tasks.items():
            shared.update({f"task/{task}/{key}": value for key, value in values.items()})
        manifest["domains"][domain] = {**save(paths[domain], shared), "tasks": {VARIANTS[n][1]: n for n in names}}
    write_manifest(ROOT / "manifest.json", manifest)


if __name__ == "__main__":
    main()
