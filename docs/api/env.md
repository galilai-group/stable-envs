# Env

`snv.Env` is the base class of every environment. `snv.TwoRoom`, `snv.CartPole` and the rest share its shape and step-output conventions and the methods on this page. An environment runs `num_envs` [batch rows](../terms.md#batch-row) on one device: you reset and step it, save and restore its [state](../terms.md#state), set its [variation](../terms.md#variation), and render [frames](../terms.md#frame) from any state you kept.

=== "Step and render"

    ```python
    import torch
    import stable_envs as snv

    env = snv.TwoRoom(num_envs=4, device="cpu")
    state = env.reset(seed=0)
    out = env.step(torch.zeros(4, 8, 2), frames=slice(None))  # 8 steps, every state and frame
    print(out["reward"].shape)      # torch.Size([4, 8])
    print(out["frames"].shape)      # torch.Size([4, 8, 224, 224, 3])
    print(env.render(state).shape)  # torch.Size([4, 224, 224, 3]), a saved state, no stepping
    ```

=== "Variation"

    ```python
    env.set_variation({"agent.color": [255, 0, 0]})  # a red agent from now on
    print(env.get_variation().shape)                 # torch.Size([4, 23])
    rows = torch.as_tensor(env.sample_variation(4))  # one sampled row per batch row
    print(env.render(state, variation=rows).shape)   # torch.Size([4, 224, 224, 3])
    env.close()
    ```

## Shapes

| Call | Takes | Returns |
|---|---|---|
| `reset(seed, options)` | an int, None or `B` seeds, and a dict or None | State, a TensorDict with batch size `(B,)` |
| `reset(seed, options, rows=rows)` | the same, and a `(B,)` bool mask or row indices | State with batch size `(B,)` |
| `step(actions)` | `(B, *A)` or `(B, T, *A)` | a [step result](../terms.md#step-result) with batch size `(B,)`, see [Step outputs](#step-outputs) |
| `step(actions, rows=rows)` | the same, and a `(B,)` bool mask or row indices | a step result with batch size `(B,)` |
| `get_state()`, `state` | nothing | State with batch size `(B,)` |
| `set_state(state)` | State with batch size `(B,)` | None |
| `set_task(rows, seed, options)` | a row mask or indices, and None or one seed per row | State with batch size `(B,)` |
| `goal_render_state(state)` | State with batch size `(N,)` | the goal frame as a RenderState or `(N, state_dim)` compact rows, for `render` |
| `source_info(state)` | State with batch size `(N,)` | the upstream info, a TensorDict with batch size `(N,)` |
| `set_state(state, rows=rows)` | State with batch size `(B,)`, and a `(B,)` bool mask or row indices | None |
| `render(x)` | None for the live state, a state with batch size `(N,)`, or `(N, state_dim)` compact rows | `(N, H, W, 3)` uint8 frames |
| `get_variation()` | nothing | `(B, variation_dim)` float32 |
| `set_variation(v)` | a dict of leaf values, or a `(variation_dim,)` or `(B, variation_dim)` row | `(B, variation_dim)` float32 |
| `sample_variation(n)` | a row count | `(n, variation_dim)` float32 NumPy array |

`snv.State` and `snv.StepResult` are both `tensordict.TensorDict`. `snv.VariationLike` is what `set_variation` and `render(variation=...)` accept: a mapping of leaf paths to values, or a tensor or NumPy row.

## Step outputs

```text
step(actions, *, states=slice(None), frames=slice(-1, None))
```

`actions` is `(B, A)` for one action per batch row or `(B, T, A)` for a sequence, with `T` at least 1. Discrete actions use `A = 1`, and a single discrete action can also be an integer tensor of shape `(B,)`. `step` keeps the dtype you pass. `states` and `frames` are keyword-only Python slices over the states after each action, independent of each other, and `None` turns that history off. The first output is the state after the first action, not the state you started from.

| You want | `states` | `frames` |
|---|---|---|
| all states, final frame (default) | `slice(None)` | `slice(-1, None)` |
| final state and frame only | `None` | `slice(-1, None)` |
| outputs only, no state and no frame (fastest; pass `state=False`) | `None` | `None` |
| all states, no rendering | `slice(None)` | `None` |
| all states and frames | `slice(None)` | `slice(None)` |
| States at 0, 4, 8... and frames at 3, 7, 11... | `slice(None, None, 4)` | `slice(3, None, 4)` |

Slices follow Python's rules for clipping, negative indices and negative strides. A reverse slice changes the order of the outputs, not the order the simulation runs in. A selector must be a slice or `None`, and an integer raises `TypeError`. `step` checks selectors, strides and action shapes before it moves the simulation. A bad call leaves the environment where it was.

| Key | Shape | Notes |
|---|---|---|
| `state` | batch `(B,)` | the state after the last action; missing with `state=False` |
| `states` | batch `(B, S)` | the `S` selected states, missing when `states=None` |
| `frames` | `(B, F, H, W, 3)` uint8 | the `F` selected frames, missing when `frames=None` |
| `valid` | `(B, T)` | whether each action ran |
| `state_valid`, `frame_valid` | `(B, S)` and `(B, F)` | whether each selected state or frame is real, in output order |

A single action counts as a sequence of length one: `frames` is `(B, 1, H, W, 3)` even then, and `frames[:, 0]` is the default final frame. An empty `frames` slice gives `F = 0` and renders nothing. Task outputs such as `reward` and `terminated` keep the names and dtypes of the [upstream library](../terms.md#upstream-library), and gain a time axis for a sequence. Classes without RGB output need `frames=None`.

Each batch row stops at its first termination or truncation and skips the rest of its actions. The transition that ended it is valid, and its later task outputs are zero. Its later selected states and frames repeat the final one with `state_valid` and `frame_valid` set to false. `step` never resets a batch row. The next `step` call steps every batch row again, and a single action after the end behaves as it does in the upstream library.

Returned states and frames own their memory, and later calls leave them unchanged. A few classes return the same task output tensor at every step, such as `info.goal` of `SimplePointMaze`; treat it as read-only. Selecting fewer frames skips rendering, while physics still runs for every action. Calling `get_state()` right after `step()` copies `result["state"]` again. `state=False` (keyword-only, default True) skips building the final state, which lowers the cost of each call for classes with a large state such as PushT; call `get_state()` when you need it. Send a sequence only when you already know every action in it. To branch from a state, use a second environment with `set_state`.

## Some batch rows

`reset(seed, options, rows=rows)` starts a new episode in the rows that `rows` selects. `step(actions, rows=rows)` steps only those rows. `set_state(state, rows=rows)` copies only those rows of a full `B`-row state into the environment: a selected row then equals that row after `set_state(state)`. `rows` is a `(B,)` bool mask or a sequence of row indices. The other rows keep their state, and with `reset` also their variation, bit for bit, up to the zero padding of the history leaves (`state_history_leaves`, such as the PushT action history). PushT sizes its contact cache for the body shapes of all rows. Thus a partial reset or restore can move the cache of the other rows to different slots, but the cached values do not change. A selection of no row changes nothing: `reset` returns the State, and `step` returns outputs with every row held.

```python
env = snv.CartPole(num_envs=4, device="cpu")
env.reset(seed=0)
env.step(torch.zeros(4, dtype=torch.int64), rows=[0, 2])     # rows 1 and 3 keep their state
env.reset(seed=7, rows=[False, True, False, True])            # rows 1 and 3 restart as in reset(seed=7)
env.reset(seed=[None, 11, None, 12], rows=[1, 3])             # one seed for each row
```

`reset` takes None, an int, or a list of `B` seeds, one for each row, also without `rows`:

- An int seed `s` gives row `i` the seed `s + i` on every class, with or without `rows`.
- A list of seeds needs a class with `row_seeds`: classic control, DM Control, Fetch, PushT, `PyFlytRocketLanding`, Craftax and the OGBench mazes. Another class raises `NotImplementedError`. A row with an int seed starts the episode that this seed starts, in one full reset. A row with None continues its random stream, as in `reset(seed=None)`. Entries for rows that `rows` does not select are ignored. A row seed must be an int in `[0, row_seed_limit)`: `2**32` for DM Control and the OGBench mazes, `2**31` for Craftax and `2**63` for the others.
- Per-row `variation_values` in `options` have `B` rows, also with `rows`. The rows that `rows` does not select are ignored.

A reset with `rows` resets the full batch and copies the selected rows into the State and variation that it keeps; the rows without a seed reset first. A seeded reset with `rows` also reseeds the random streams of the other rows that the State does not hold, such as a sampler of the next reset. If a reset raises, the State and variation stay as they were.

A row that `step` selects gets the state and task outputs of the same row in `step(actions)`. A row that it does not select is held like a row that finished: its `valid` entries are false and its task outputs are zero. The actions of the other rows must still be valid: the DM Control classes check that every action is finite, and the MuJoCo Warp backend of `MSHumanLocomotion` steps every row and then restores the others, so an action of another row can still cause an error. The DM Control `mjwarp` and `mjx` backends raise `ValueError` for a step with `rows`. A step with `rows` runs the step loop and not a family's fused sequence step, so a long sequence can cost more than without `rows`.

## Construction

`num_envs` is fixed at construction, and `len(env)` equals it. Families add their own keywords, such as `simulation_backend`, which their [environment pages](../environments.md) describe.

`device` decides where the environment runs and where every returned tensor lives. Its default depends on the class:

| Default `device` | Classes |
|---|---|
| the global `default_device`, which is `"auto"` unless you change it with `snv.set` | classic control, navigation, PushT, Craftax, Miniworld, MS-Human, Roadster |
| `"cuda"` | DM Control, OGBench mazes |
| `"cpu"` | Fetch, `OGBCube`, `OGBScene`, `PyFlytRocketLanding` |

`"auto"` picks CUDA when torch can see a GPU, and the CPU otherwise.

::: stable_envs.env.Env
    options:
      show_root_heading: false
      members: false

These class attributes are what `snv.info` reads without building anything:

| Attribute | Meaning |
|---|---|
| `family`, `domain` | The family ID and the task group inside it, which `snv.list_envs` filters on |
| `name` | The environment slug that `env.id` returns, such as `"two-room"` |
| `reference_id` | The upstream library's id this class is compared with, such as `"CartPole-v1"`, or None |
| `default_size` | Frame size in pixels when `size` is omitted |
| `native_size` | The only `size` that the class draws, or None when the class draws any size |
| `requires_cuda` | True when the class has no CPU path |

## Lifecycle

Closing releases only what that environment owns. Rendering contexts that several environments share in one process stay alive for the life of the process, and the other environments keep working. After `close`, `reset`, `step`, `get_state`, `set_state` and `render` raise `RuntimeError`.

::: stable_envs.env.Env.reset

::: stable_envs.env.Env.step

::: stable_envs.env.Env.close

::: stable_envs.env.Env.closed

## State

`get_state` and the `state` property return a copy of the live state that later steps leave unchanged. `set_state` needs a full state with exactly `num_envs` batch rows, refuses anything else, and returns `None`. The environment has to use a variation compatible with the one the state came from: a state carries only part of the configuration.

::: stable_envs.env.Env.get_state

::: stable_envs.env.Env.state

::: stable_envs.env.Env.set_state

### Source info

`source_info(state)` gives the info that the upstream library returns for each batch row of a state, with the upstream keys. It reads only the state, so it also works on a state that you saved or loaded. It is not `snv.info(name)`, which gives the registry metadata of a class. These classes compute it:

| Class | Keys |
|---|---|
| `OGBCube`, `OGBScene` | The keys of OGBench's task mode: `proprio/...`, `privileged/...`, `prev_qpos`, `prev_qvel`, `qpos`, `qvel`, `control` and `time`, then `success` and `goal`, the goal observation. Upstream returns `success` only from `step` and `goal` only from `reset`; `source_info` returns both for every state. Scene also has `prev_button_states` and `button_states`. After `set_task`, the result also has the `privileged/target_*` keys of OGBench's data-collection mode, for every row, and `goal` is NaN in the changed rows; `privileged/target_task` is an index into `("cube", "button", "drawer", "window")`, where OGBench gives the name. |
| DM Control classes | dm_control's observation keys of the task, such as `position`, `velocity` and `to_target`, and the info of a step: `qpos`, `qvel`, `score`, and `success` with the other info keys of the task where `step` gives them. The acceleration sensors (`touch`, `imu` and `force_torque`) are the values at the positions and velocities of the state, as dm_control computes them after a reset. The Reacher classes also have `finger_position`, the x and y of the finger geom, which is also in the `info` output of `step`. |
| `PushT`, `PushTDiscrete` | The keys of diffusion_policy's PushT: `pos_agent`, `vel_agent`, `block_pose`, `goal_pose` and `n_contacts`. `goal_pose` comes from the goal leaves of the state's variation, as in the source. |
| The Fetch classes | Gymnasium-Robotics' observation dict, `observation`, `achieved_goal` and `desired_goal`, and `is_success`, the key of its step info. After a PickAndPlace step the values equal the source up to rounding; see [Fetch](../environments/fetch.md#task). |
| The OGBench mazes | `observation` (OGBench's state observation), `xy`, `qpos`, `qvel`, `prev_qpos`, `prev_qvel` and `success`. Upstream returns `xy`, `qpos`, `qvel`, `prev_qpos`, `prev_qvel` and `success` only from `step`. After a reset, `prev_qpos` and `prev_qvel` are the `qpos` and `qvel` of the reset. |

The other classes raise `NotImplementedError`. Some of them return info in the task outputs of `step`.

::: stable_envs.env.Env.source_info

### Task changes

`set_task(rows, seed, options)` gives the selected rows a new task mid-episode, drawn as the upstream library draws it, and returns the state. The other rows do not change. A `None` seed draws from the row's own generator, as the upstream library does. An integer seed draws from a generator seeded with it, and leaves the row's own generator as it is, so later unseeded resets do not depend on it. `OGBCube` and `OGBScene` run OGBench's data-collection `set_new_target`, with the seed as Gymnasium seeds `np_random`. Cube targets a new cube pose. Scene targets the cube, a button, the drawer or the window. Until the next `reset`, such a row scores its target only, and a Scene cube that leaves the workspace is not put back, as in OGBench's data-collection mode. The state keeps `task/mode` and `task/target/...`, so `set_state` restores the change. OGBench has no goal observation or goal image in this mode, so `source_info` gives a NaN `goal` for these rows and `goal_render_state` refuses them. These classes take no options. With `simulation_backend="mjwarp"`, `set_task` and `set_state` of such a state raise `NotImplementedError`. The other classes raise `NotImplementedError`.

::: stable_envs.env.Env.set_task

## Specs

Each spec describes one batch row, without the batch axis, using the [spec classes](specs.md).

::: stable_envs.env.Env.state_spec

::: stable_envs.env.Env.action_spec

::: stable_envs.env.Env.frame_spec

::: stable_envs.env.Env.variation_spec

## Variation

`set_variation` installs a variation that stays until you change it. Every later `reset` restores the values you set for each leaf its options skip. Reset options sample or set leaves for one episode only. The property `reset_option_keys` lists the keys that `reset` accepts in `options`: `"variation"`, `"variation_values"` and the keys of the class attribute `extra_reset_options`. Another key raises `ValueError`, and the environment does not change. `variation_space` is the instance's [`stable_envs.spaces.Dict`](specs.md#spaces) of leaves, and `get_variation()` is the compiled form that rendering and physics read. [Randomize appearance and physics](../tutorials/variation.md) walks through both.

::: stable_envs.env.Env.variation_dim

::: stable_envs.env.Env.variation_names

::: stable_envs.env.Env.default_variation

::: stable_envs.env.Env.get_variation

::: stable_envs.env.Env.set_variation

::: stable_envs.env.Env.sample_variation

::: stable_envs.env.Env.variation_values

::: stable_envs.env.Env.draw_reset_values

`dynamics_variation_leaves` is a frozenset of the variation leaves that change dynamics, such as `physics.gravity` on CartPole, and every other leaf changes only the picture. `physics_variation_leaves` is narrower: the leaves the DM Control and Roadster simulators read as physics parameters. It's empty for the other families.

::: stable_envs.env.Env.physics_variation_leaves

## Rendering

`render(x)` is the one public way to draw frames. It does not change the live simulation. `x` is one of these forms:

- None: the frames of the live batch rows.
- A full state from `reset`, `step` or `get_state`, with any batch size `N`. `PyFlytRocketLanding` is the exception: it needs exactly `num_envs` batch rows.
- Compact rows `(N, state_dim)`, NumPy or Torch, as `sample_states` returns them.
- A RenderState from `to_render_state`, for `OGBCube`, `OGBScene`, `PushT`, `PushTDiscrete` and `PyFlytRocketLanding`.

A state draws with its own variation. Compact rows draw with the current variation, or with `variation=` for this call only. `render(state)` checks only the state fields that the frame reads: their presence, shape and finite values. `set_state` checks the full state.

Some classes do not draw compact rows. Classes with `state_dim` 0, such as `PushT`, `MiniWorldMovingBlockWorld` and the Craftax classes, refuse them. `PyFlytRocketLanding` draws rows on CUDA only. `OGBCube`, `OGBScene` and the Roadster classes draw rows on each device. A form that the class does not draw raises `TypeError`, and the message gives the forms that the class accepts.

`native_size` is the only `size` that a class draws, or None when the class draws any size. Classic control, navigation and Craftax set it, because their upstream libraries draw each primitive in fixed pixels. Another `size` raises `ValueError`.

::: stable_envs.env.Env.render

### Goal frames

`render(env.goal_render_state(state))` draws the goal frame of each batch row: the scene with its bodies at the goal, as the upstream library draws its goal image. `goal_render_state` returns a RenderState or compact rows. `render` draws them, and `set_state` refuses them, so a goal frame cannot become the live state. These classes have it:

| Class | Goal frame |
|---|---|
| `PushT`, `PushTDiscrete` | The goal image of the source reset. The reset records the drawn scene after it sets the goal state and steps the physics once, and the state keeps it in `anchor/goal_scene/...`, so the bodies, contacts and action marker are those of the source goal image. A RenderState. |
| `TwoRoom`, `TwoRoomTarget`, `Piecewise` | The agent at the target, as the source's target image. Compact rows, which draw with the current variation. |
| `OGBCube`, `OGBScene` | The scene where OGBench's task-mode reset takes its goal observation: the cubes at the goal after two random steps, the arm at its sampled pose, and Scene's buttons, drawer and window at the goal. The state keeps it in `task/goal_scene/...`. A RenderState. OGBench's own Cube goal image draws the body poses of one physics substep earlier, because Cube's step runs no `mj_forward` after its last substep. |

The other classes raise `NotImplementedError`.

::: stable_envs.env.Env.goal_render_state

::: stable_envs.env.Env.sample_states

::: stable_envs.env.Env.describe

## Metadata

::: stable_envs.env.Env.num_envs

::: stable_envs.env.Env.has_dynamics

::: stable_envs.env.Env.class_name

::: stable_envs.env.Env.id

::: stable_envs.env.Env.resolve_device

::: stable_envs.env.Env.state_names_of

::: stable_envs.env.Env.render_state_dim

::: stable_envs.env.Env.render_state_names

## Family hooks

A family implements these hooks; see [Adding an environment](../contributing/environment.md#renderer).

::: stable_envs.env.Env.make_variation_space

::: stable_envs.env.Env.scene
