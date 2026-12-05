# Navigation

A point agent moves through a flat arena to a target, past walls, doors or motion-bias zones depending on the task. The five classes reimplement the 2D navigation tasks of [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) in Torch, Numba and JAX, and the tests check that resets, [state](../terms.md#state) and step outputs equal those of a pinned stable-worldmodel.

```python
import stable_envs as snv

with snv.TwoRoom(num_envs=8, device="cpu") as env:
    state = env.reset(seed=0)
    print(env.render().shape)      # torch.Size([8, 224, 224, 3])
```

## Install

TwoRoom, TwoRoomTarget, Piecewise and PiecewiseZones run with the core install. SimplePointMaze needs the `navigation` extra for Matplotlib, and so does Piecewise's `rendering.render_bias_field` leaf. The extra also installs Numba for the CPU kernels, and TwoRoom on CUDA needs the `navigation-gpu` extra. When a JAX TwoRoom is built, stable-envs turns off JAX's GPU memory preallocation, so that Torch keeps its GPU memory. See [JAX GPU memory](../environment-variables.md#jax-gpu-memory).

## Task

The agent moves to a target. TwoRoom, Piecewise and SimplePointMaze terminate the episode when it reaches the target, and TwoRoomTarget and PiecewiseZones return only the state, with no reward or episode flags. Each class in [Classes](#classes) gives its arena and its success condition.

## State

The state is [folded](../api/index.md#read-a-state-field). The fields of one dtype are in one leaf:

| Class | Leaf | Fields |
|---|---|---|
| TwoRoom, TwoRoomTarget, Piecewise | `navigation/float32` | `agent/position`, `target/position` |
| PiecewiseZones | `navigation/float32` | `agent/position` |
| SimplePointMaze | `simple_point_maze/float64` | `agent/position` |
| | `simple_point_maze/float32` | `goal/position`, `task/cached_goal_agent_position` |
| | `simple_point_maze/bool` | `task/state_is_float64` |

Read a field by name:

```python
with snv.TwoRoom(num_envs=8, device="cpu") as env:
    state = env.reset(seed=0)
    print(snv.get_field(state, "target.position").shape)  # torch.Size([8, 2])
```

## Simulation

TwoRoomTarget, Piecewise and PiecewiseZones take `simulation_backend`. `"auto"` (the default) steps CPU batches with the Numba kernel when Numba imports and uses Torch otherwise, and `"torch"` and `"numba"` select one implementation. Both give the same state and task outputs.

### TwoRoom backends

TwoRoom runs on CPU or CUDA and takes and returns Torch tensors. One call of a Numba kernel moves every agent in the batch and computes the state, the observation, the reward and the termination flags. With `simulation_backend="jax"`, JAX steps the batch on the GPU. JAX comes with the core install, but CUDA also needs `stable-envs[navigation-gpu]`:

```python
# needs the navigation-gpu extra; CUDA only
import torch
import stable_envs as snv

with snv.TwoRoom(num_envs=1024, device="cuda", simulation_backend="jax") as env:
    env.reset(seed=0)
    actions = torch.zeros(1024, 2, device="cuda")
    result = env.step(actions, states=None, frames=None)
```

The first step compiles the physics kernel and, on supported CUDA installs, the shared Torch task outputs. Run a few warm-up steps before you measure throughput. A new batch shape can compile again. Torch and JAX exchange tensors through DLPack on the selected device, without copying them to CPU while stepping. If the JAX CUDA runtime is missing, the error names the extra to install.

For TwoRoom, `simulation_backend="auto"` uses the Numba kernel on every device when Numba imports. Without Numba, it uses JAX on CPU and Torch on CUDA. The choice is the same at every batch size ([Physics backends](../performance-tuning.md#physics-backends)). On CUDA, `TwoRoom` and `TwoRoomTarget` draw a batch of fewer than `large_renderer_min_rows` frames with the Numba compositor on the CPU, and move the frames to CUDA in one copy ([Renderers](../performance-tuning.md#renderers)).

The choice is fixed at construction. Set `simulation_backend="torch"`, `"jax"` or `"numba"` to choose yourself. Torch and JAX use the requested device. On CUDA, TwoRoom's Numba kernel steps a host copy of the batch rows that it keeps between steps: each step copies the actions to the host, then moves the new rows, the state and the outputs to the device in one copy. A reset, restore or other change of the rows on the device refreshes the host copy. TwoRoomTarget, Piecewise and PiecewiseZones run Numba on CPU only. On CUDA, a Torch step of one action replays one captured CUDA graph. The graph also writes the state and the outputs into one buffer, and one copy of this buffer gives the whole result. SimplePointMaze steps the same way on CUDA while no environment holds a float64 state and the actions are not float64. On the CPU, a Numba or Torch step raises a `ValueError` when the new state holds NaN or infinite values. CUDA steps don't check this, because the check reads the state back to the host. JAX steps don't check it either, because JAX steps don't wait for the device. `get_state()` checks the state on every device and backend. `env.simulation_backend` reports the selected implementation, and all three give the same state and task outputs.

## Rendering

TwoRoom, TwoRoomTarget, Piecewise and PiecewiseZones draw each dot as a normalized Gaussian over a base image. On CUDA a Triton kernel draws the dots, and on CPU a Numba kernel draws them with one frame per thread. The `navigation` extra installs Numba. Both kernels give the same bytes as the Torch path, and `backend="torch"` selects the Torch path on CPU.

SimplePointMaze draws a `Scene2D` that reproduces its Matplotlib figure in each [frame](../terms.md#frame). Only the `info.goal` image comes from Matplotlib.

## Variation

Every class has `agent.color`, `agent.radius`, `agent.speed` and `background.color` [variation leaves](../tutorials/variation.md). The other leaves set the layout: the wall and doors of TwoRoom, the zone biases of Piecewise and the walls of SimplePointMaze. `env.dynamics_variation_leaves` lists the leaves that change the dynamics.

TwoRoom, Piecewise and SimplePointMaze have every leaf of their source class, and PiecewiseZones has the leaves of the source Piecewise that it draws. `reset(seed, options={"variation": [...]})` samples the named leaves for each environment from the distributions of the source, in its order. `["all"]` samples every leaf, and a group name, such as `"door"` or `"walls"`, samples the leaves of the group. `variation_values` sets every leaf. An int seed gives each environment the values that the source draws with that seed.

Some leaves have a rule of the source. A sampled leaf with a rule is sampled again until its value obeys the rule. A sampled group is sampled again until every leaf of the group obeys its rule, and `["all"]` does the same for all the leaves:

| Class | Leaf | Rule |
|---|---|---|
| TwoRoom | `door.size` | One of the first `door.number` doors has a half-extent of at least 1.1 times `agent.radius`. |
| TwoRoom | `agent.position` | The start position is not in the band of the wall. |
| SimplePointMaze | `agent.position`, `goal.position` | The disc does not touch one of the first `walls.number` walls. |
| SimplePointMaze | `walls.positions` | Each of the first `walls.number` walls is in the arena and touches neither the agent disc nor the goal disc. |

When the options sample a leaf of a rule and keep a leaf that the rule reads at its value, the reset can break the rule. Then the reset raises `ValueError` where the source raises `AssertionError`, and the variation does not change. Sample the dependent leaves together, for example `["agent.radius", "door.size"]` or `["walls", "agent", "goal"]`. A SimplePointMaze reset without `options["variation"]` does not check the rules of the leaves from `set_variation`. `wall.border_color` and `task.min_steps` have no effect, also in the source.

TwoRoom, TwoRoomTarget, Piecewise, PiecewiseZones and SimplePointMaze take one seed for each environment. `reset(seed=seeds, rows=rows)` starts each selected environment from its own seed in one call.

The scalar leaves of SimplePointMaze, such as `agent.radius`, have the shape `(1,)`. The source gives them the shape `()`. The values and the variation rows are the same.

## Classes

### TwoRoom

A wall with doors splits the arena into two rooms, and the agent moves through a door to a target in the other room. The target is invisible in the frame by default. The state keeps its position, and a restored state keeps the task.

Set the `rendering.render_target` leaf to 1 to draw the target, as the source draws it with `render_target=True`. The task stays the same. The renderer reads the target from the full state, so `render()` and `render(state)` draw it and compact rows from `sample_states` raise `ValueError`. Rows from `goal_render_state` draw the target under the agent. The `target.color` and `target.radius` leaves set its appearance.

**Success:** the episode terminates when the agent is less than 16 px from the target.

<!-- env: TwoRoom -->

### TwoRoomTarget

This class draws the TwoRoom arena with a visible target, and the target position is part of the renderer input.

<!-- env: TwoRoomTarget -->

### Piecewise

The arena is one open room with zones, and each zone adds a motion bias to the agent. The `grid_n` argument splits the arena into `grid_n` × `grid_n` zones, as the `grid_n` argument of the source does. The default is 2, which gives four zones. Zone `i = row * grid_n + column` has the `zones.bias_<i>` and `zones.color_<i>` leaves, so the number of leaves changes with `grid_n`.

By default the zones and the target are invisible in the frame. The `rendering.render_zones` leaf draws each zone with its `zones.color_<i>`, the `rendering.render_target` leaf draws the target, and the `rendering.render_bias_field` leaf draws the bias arrows, as the source draws them. With `rendering.render_target` set to 1, rows from `goal_render_state` draw the target under the agent, as the source draws its target image.

**Success:** the episode terminates when the agent is less than 16 px from the target.

<!-- env: Piecewise -->

### PiecewiseZones

This class draws the Piecewise arena with a different color for each zone. It takes the `grid_n` argument of Piecewise.

<!-- env: PiecewiseZones -->

### SimplePointMaze

A point moves in a 5 × 5 arena with rectangular walls toward a goal. The frame is 500 × 500 px, as in the source's Matplotlib figure.

The `max_walls`, `min_walls`, `wall_min_size` and `wall_max_size` arguments set the walls, as the arguments of the same names of the source do. `walls.shape` and `walls.positions` hold `max_walls` walls, `walls.number` is from `min_walls` to `max_walls`, and the sides of a wall are from `wall_min_size` to `wall_max_size`. The defaults are 6, 4, 0.5 and 1.5. The default variation has 5 walls at positions from a fixed seed, as in the source. If these walls break the wall rule, or if 5 is not from `min_walls` to `max_walls`, the constructor raises `ValueError`. The source raises `AssertionError` then.

The goal is visible by default. Set the `rendering.show_goal` leaf to 0 to hide it in the frames and in `info.goal`, as the source hides it with `show_goal=False`. The goal stays the task, and `goal.color` keeps its value.

`goal_render_state(state)` returns the goal frame as compact rows: the agent at `task.cached_goal_agent_position` and the goal at `goal.position`. `render` draws them as the source draws its goal image.

**Success:** the episode terminates when the agent is inside the goal radius. The reward is 1 at the goal and -0.01 for every other step.

**Goal image:** `info.goal` is the Matplotlib figure of the goal that `reset` and `set_state` draw, and every step returns the same image tensor. Don't write into it. For `(B, T)` actions, `info.goal` is a view of this image along the time axis. When an environment's episode ends inside the sequence, `info.goal` is a copy with zeros after the end.

<!-- env: SimplePointMaze -->

## Limitations

Each class renders only at its fixed native size. Resize the output for a smaller frame.
