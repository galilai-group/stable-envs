"""DM Control variation leaves at reset, the light scale down to 0, and the Finger Spin and Turn Easy leaves."""

import os
import tempfile

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")

import stable_envs as se  # noqa: E402
from stable_envs._core.state_schema import get_field, unfold  # noqa: E402
from tests.helpers.reference.dmc_suite import SuiteReference  # noqa: E402
from tests.helpers.reference.semantics import compare_state  # noqa: E402

DMC = sorted(name for name in se.list_envs() if name.startswith("DMC"))
TRACKCOM = {
    "DMCSwimmerSwimmer6",
    "DMCCheetahRun",
    "DMCHopperHop",
    "DMCHumanoidWalk",
    "DMCQuadrupedWalk",
    "DMCWalkerWalk",
}
#: State tolerance against a recompiled model: an analytic mass change agrees with a recompile to 1e-12, which a
#: contact-rich rollout amplifies (as in tests/helpers/reference/gates/dmc_physics.py).
PHYSICS_TOL = 1e-6
STEPS = 200
#: Rendered rows for the frame comparisons.
ROWS = 4
#: Source environments with their GL contexts stay open for the process: tearing one down corrupts the others.
_SOURCES: dict = {}


def _make(name, num_envs=2):
    return se.make(name, num_envs=num_envs, device="cpu", **({"backend": "opengl"} if name in TRACKCOM else {}))


def _variation(env):
    return env.get_variation().detach().cpu().numpy()


def _columns(env, prefix=""):
    return {path: slice(o, o + w) for path, o, w in env.variation_space.flat_layout() if path.startswith(prefix)}


@pytest.mark.parametrize("name", DMC)
def test_reset_samples_every_leaf_per_row(name):
    """``["all"]`` samples every leaf for each row, within its bounds, and the same seed draws the same rows."""
    with _make(name) as env:
        default = _variation(env)
        env.reset(seed=3, options={"variation": ["all"]})
        drawn = _variation(env)
        for path, columns in _columns(env).items():
            node = env.variation_space._walk(path)
            values = drawn[:, columns]
            if hasattr(node, "low"):
                low, high = np.asarray(node.low, np.float64).reshape(-1), np.asarray(node.high, np.float64).reshape(-1)
                assert (values >= low - 1e-6).all() and (values <= high + 1e-6).all(), path
                assert not np.array_equal(values, default[:, columns]), path
                assert not np.array_equal(values[0], values[1]), path
            else:
                assert set(values.reshape(-1).tolist()) <= set(range(int(node.start), int(node.start) + node.n)), path
        assert env.render().shape[0] == env.num_envs
        env.reset(seed=3, options={"variation": ["all"]})
        assert np.array_equal(_variation(env), drawn)
        env.reset(seed=3)
        assert np.array_equal(_variation(env), default)


def test_group_name_samples_its_leaves():
    with _make("DMCFingerTurnHard") as env:
        default = _variation(env)
        env.reset(seed=4, options={"variation": ["spinner", "light.diffuse_scale"]})
        drawn = _variation(env)
        for path, columns in _columns(env).items():
            changed = not np.array_equal(drawn[:, columns], default[:, columns])
            assert changed == (path.startswith("spinner.") or path == "light.diffuse_scale"), path


def test_each_leaf_has_its_own_stream():
    """Two leaves with the same bounds draw different values from one seed."""
    with _make("DMCCheetahRun") as env:
        state = env.reset(seed=8, options={"variation": ["gravity"]})
        x, y = get_field(state, "physics/gravity/x"), get_field(state, "physics/gravity/y")
        assert not torch.equal(x, y)


def test_a_seeded_row_reset_equals_a_fresh_reset():
    """``reset(seed=array, rows=...)`` gives a row the variation and State of row 0 of a fresh reset with its seed."""
    options = {"variation": ["all"]}
    with _make("DMCReacher") as env, _make("DMCReacher", num_envs=1) as fresh:
        env.reset(seed=0)
        state = env.reset(seed=np.array([5, 17]), rows=[1], options=options)
        expected = fresh.reset(seed=17, options=options)
        assert np.array_equal(_variation(env)[1], _variation(fresh)[0])
        compare_state(unfold(state[1:]), unfold(expected))


def test_appearance_values_at_reset_draw_as_set_variation_does():
    values = {
        "material.self": np.array([[0.9, 0.1, 0.1], [0.1, 0.2, 0.9]]),
        "light.diffuse_scale": np.array([[0.0], [1.5]]),
        "floor.color": np.array([[0.9, 0.9, 0.1, 0.1, 0.1, 0.1], [0.3, 0.3, 0.3, 0.6, 0.6, 0.6]]),
        "target.shape": np.array([[0], [1]]),
    }
    with _make("DMCFingerTurnEasy") as env:
        state = env.reset(seed=2, options={"variation_values": values})
        at_reset = env.render(state)
        env.set_variation(values)
        assert torch.equal(env.render(state), at_reset)


def _source(cls):
    if cls not in _SOURCES:
        _SOURCES[cls] = cls.reference_env()
    return _SOURCES[cls]


def _mse(a, b):
    return float((((np.asarray(a, np.float64) - np.asarray(b, np.float64)) / 255.0) ** 2).mean())


def _frames_against_source(name, variation, edit):
    """Our frames under ``variation`` and the source's with ``edit`` applied to its compiled model, at sampled rows.

    Return the residual with the leaf, the residual at the default, and the residual of our default frames against
    the source's frames with the leaf (what ignoring the leaf costs).
    """
    with _make(name, num_envs=1) as env:
        cls = type(env)
        rows = env.sample_states(ROWS, np.random.default_rng(0))
        ref = _source(cls)
        model = ref.physics.model
        kept = {
            field: np.array(getattr(model, field), copy=True)
            for field in ("geom_rgba", "site_type", "site_size", "light_diffuse")
        }
        try:
            plain = cls.reference_render(ref, rows)
            edit(ref.physics)
            leaf = cls.reference_render(ref, rows)
        finally:
            for field, value in kept.items():
                getattr(model, field)[:] = value
        ours = env.render(torch.as_tensor(rows), variation=variation).cpu().numpy()
        default = env.render(torch.as_tensor(rows)).cpu().numpy()
    return _mse(ours, leaf), _mse(default, plain), _mse(default, leaf)


def _site(physics, name):
    return physics.model.site(name).id


def _caps(color):
    def edit(physics):
        for geom in ("cap1", "cap2"):
            physics.model.geom_rgba[physics.model.geom(geom).id] = [*color, 1.0]

    return edit


def _box(radius):
    def edit(physics):
        target = _site(physics, "target")
        physics.model.site_type[target] = 6  # mjGEOM_BOX
        physics.model.site_size[target] = radius

    return edit


def _dark(physics):
    physics.model.light_diffuse[:] = 0.0


FRAME_CASES = [
    ("DMCCartpoleSwingup", {"light.diffuse_scale": [0.0]}, _dark),
    ("DMCFingerTurnHard", {"light.diffuse_scale": [0.0]}, _dark),
    ("DMCFingerSpin", {"spinner.color": [0.1, 0.8, 0.2]}, _caps((0.1, 0.8, 0.2))),
    ("DMCFingerTurnEasy", {"spinner.color": [0.1, 0.8, 0.2]}, _caps((0.1, 0.8, 0.2))),
    ("DMCFingerTurnEasy", {"target.shape": [0]}, _box(0.07)),
]


@pytest.mark.parametrize("name,variation,edit", FRAME_CASES, ids=[f"{c[0]}-{next(iter(c[1]))}" for c in FRAME_CASES])
def test_leaf_frames_match_the_source_model(name, variation, edit):
    """The leaf draws what the source draws with the same edit of its compiled model."""
    residual, default, ignored = _frames_against_source(name, variation, edit)
    print(f"{name} {variation}: MSE {residual:.3g} (default {default:.3g}; {ignored:.3g} with the leaf ignored)")
    assert residual < 0.5 * ignored


def test_spin_target_shape_draws_nothing():
    """Spin makes its target transparent, so its shape leaf moves no pixel, as in the source."""
    with _make("DMCFingerSpin", num_envs=1) as env:
        assert "target.shape" in env.undrawn_variation_leaves
        rows = torch.as_tensor(env.sample_states(ROWS, np.random.default_rng(1)))
        assert torch.equal(env.render(rows, variation={"target.shape": [0]}), env.render(rows))


def _finger_source(task, seed, edits):
    """dm_control's Finger task on the suite model recompiled with ``edits``, as the source's MJCF edit does.

    One environment for each entry of ``edits``, all seeded with ``seed``.
    """
    from dm_control import mjcf
    from dm_control.rl import control
    from dm_control.suite import finger
    from dm_control.suite.wrappers import action_scale

    envs = []
    for changes in edits:
        xml, assets = finger.get_model_and_assets()
        model = mjcf.from_xml_string(
            xml.replace(b'file="./common/', b'file="common/'),
            model_dir=os.path.dirname(finger.__file__),
            assets=assets,
        )
        for kind, element, attribute, value in changes:
            setattr(model.find(kind, element), attribute, value)
        with tempfile.TemporaryDirectory() as directory:
            mjcf.export_with_assets(model, directory, out_file_name="finger.xml")
            physics = finger.Physics.from_xml_path(os.path.join(directory, "finger.xml"))
        if task == "spin":
            dm_task = finger.Spin(random=seed)
        else:
            dm_task = finger.Turn(target_radius=finger._EASY_TARGET_SIZE, random=seed)
        env = control.Environment(physics, dm_task, time_limit=20, control_timestep=finger._CONTROL_TIMESTEP)
        envs.append(action_scale.Wrapper(env, minimum=-1.0, maximum=1.0))
    return envs


def _error(ours, theirs):
    ours, theirs = unfold(ours).exclude("physics"), unfold(theirs)
    error = 0.0
    for key in theirs.keys(True, True):
        a, e = ours[key].detach().cpu(), theirs[key].detach().cpu()
        if a.is_floating_point():
            error = max(error, float(((a - e).abs() / (1.0 + e.abs())).max()))
        else:
            assert torch.equal(a, e), key
    return error


#: ``(leaf, the model's own value, the probe value, the MJCF attributes the source writes)``.
PHYSICS_CASES = [
    ("agent.proximal_density", 1000.0, 650.0, ("geom", "proximal", "density")),
    ("agent.fingertip_density", 1000.0, 1400.0, ("geom", "fingertip", "density")),
    ("spinner.density", 1000.0, 700.0, ("geom", "cap1", "density"), ("geom", "cap2", "density")),
    ("spinner.friction", 0.1, 0.5, ("joint", "hinge", "frictionloss")),
]


@pytest.mark.parametrize("name,task", [("DMCFingerSpin", "spin"), ("DMCFingerTurnEasy", "turn_easy")])
def test_finger_physics_leaves_match_a_recompiled_source(name, task):
    """Both rows start from one seed: row 0 keeps the default and row 1 runs the leaf, as the recompiled source."""
    seed = 9
    with _make(name) as env:
        actions = np.random.default_rng(seed).uniform(-1, 1, (STEPS, 2, env.action_dim))
        for leaf, nominal, value, *targets in PHYSICS_CASES:
            ref = SuiteReference("finger", task, 2)
            try:
                ref.envs = _finger_source(task, seed, [[], [(*t, value) for t in targets]])
                for wrapper in ref.envs:
                    wrapper.reset()
                state = env.reset(
                    seed=np.array([seed, seed]), options={"variation_values": {leaf: [[nominal], [value]]}}
                )
                assert _error(state, ref.get_state()) <= PHYSICS_TOL
                # The spinner starts turning on both sides, so its own leaves act from the first step.
                kicked = env.get_state()
                get_field(kicked, "qvel")[:, -1] = 8.0
                env.set_state(kicked)
                for wrapper in ref.envs:
                    warmstart = wrapper.physics.data.qacc_warmstart.copy()
                    wrapper.physics.named.data.qvel["hinge"] = 8.0
                    wrapper.physics.forward()
                    wrapper.physics.data.qacc_warmstart[:] = warmstart
                error, moved = 0.0, 0.0
                for action in actions:
                    ours = env.step(torch.as_tensor(action), frames=None)["state"]
                    theirs, _, _ = ref.step(action)
                    error = max(error, _error(ours, theirs))
                    qpos = get_field(ours, "qpos")
                    moved = max(moved, float((qpos[1] - qpos[0]).abs().max()))
            finally:
                ref.close()
            print(
                f"{name} {leaf}={value}: largest relative State error {error:.3g}; the leaf moved qpos by {moved:.3g}"
            )
            assert error <= PHYSICS_TOL, (leaf, error)
            assert moved > 1e3 * PHYSICS_TOL, (leaf, moved)
