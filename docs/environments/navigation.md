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

TwoRoom has every leaf of stable-worldmodel's TwoRoom. `reset(seed, options={"variation": [...]})` samples the named leaves for each environment from the distributions of stable-worldmodel, in its order. `["all"]` samples every leaf, and a group name, such as `"door"`, samples the leaves of the group. The sampled `door.size` always lets the agent through one of the first `door.number` doors: one of these doors has a half-extent of at least 1.1 times `agent.radius`. When the options sample a leaf of this rule, or a leaf of the wall band that the start position must not be in, and keep a leaf that the rule reads at its value, the reset can break the rule. Then the reset raises `ValueError`, as stable-worldmodel raises `AssertionError`, and the variation does not change. Sample the dependent leaves together, for example `["agent.radius", "door.size"]`. An int seed gives each environment the values that stable-worldmodel draws with that seed. `wall.border_color` and `task.min_steps` have no effect, also in stable-worldmodel.

## Classes

### TwoRoom

A wall with doors splits the arena into two rooms, and the agent moves through a door to a target in the other room. The target is invisible in the frame by default. The state keeps its position, and a restored state keeps the task.

Set the `rendering.render_target` leaf to 1 to draw the target, as `swm/TwoRoom-v1` with `render_target=True` draws it. The task stays the same. The renderer reads the target from the full state, so `render()` and `render(state)` draw it and compact rows from `sample_states` raise `ValueError`. Rows from `goal_render_state` draw the target under the agent. The `target.color` and `target.radius` leaves set its appearance.

TwoRoom and TwoRoomTarget take one seed for each environment. `reset(seed=seeds, rows=rows)` starts each selected environment from its own seed in one call.

**Success:** the episode terminates when the agent is less than 16 px from the target.

<!-- env: TwoRoom -->

### TwoRoomTarget

This class draws the TwoRoom arena with a visible target, and the target position is part of the renderer input.

<!-- env: TwoRoomTarget -->

### Piecewise

The arena is one open room with four zones, and each zone adds a motion bias to the agent. By default the zones and the target are invisible in the frame, and the `rendering.render_bias_field` and `rendering.render_target` leaves draw them.

**Success:** the episode terminates when the agent is less than 16 px from the target.

<!-- env: Piecewise -->

### PiecewiseZones

This class draws the Piecewise arena with a different color for each zone.

<!-- env: PiecewiseZones -->

### SimplePointMaze

A point moves in a 5 × 5 arena with rectangular walls toward a visible goal. The frame is 500 × 500 px, as in the source's Matplotlib figure.

**Success:** the episode terminates when the agent is inside the goal radius. The reward is 1 at the goal and -0.01 for every other step.

**Goal image:** `info.goal` is the Matplotlib figure of the goal that `reset` and `set_state` draw, and every step returns the same image tensor. Don't write into it. For `(B, T)` actions, `info.goal` is a view of this image along the time axis. When an environment's episode ends inside the sequence, `info.goal` is a copy with zeros after the end.

<!-- env: SimplePointMaze -->

## Limitations

Each class renders only at its fixed native size. Resize the output for a smaller frame.
