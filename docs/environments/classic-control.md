# Classic control

The classic control tasks of [Gymnasium](https://gymnasium.farama.org/environments/classic_control/) ([Towers et al., 2024](https://arxiv.org/abs/2407.17032)) balance a pole on a cart, swing up a pendulum or a chain of links, and drive a car up a hill. stable-envs steps the batch in NumPy on CPU and on the GPU on CUDA, and draws it with a compiled reproduction of Gymnasium's pygame drawing.

```python
import stable_envs as snv

with snv.CartPole(num_envs=8, device="cpu") as env:
    state = env.reset(seed=0)
    print(env.render().shape)      # torch.Size([8, 400, 600, 3])
```

## Install

CartPole and Acrobot run with the core install. MountainCar, MountainCarContinuous and Pendulum draw part of their scene with pygame, which the `classic` extra installs along with Numba for the compiled CPU renderer. CUDA needs a CUDA build of torch; see [What each family needs](../install.md#what-each-family-needs).

## Task

Each class keeps Gymnasium's actions, rewards and termination, and [Classes](#classes) describes them task by task.

Each class takes the options of the Gymnasium environment's constructor, with Gymnasium's names and defaults. Every simulation backend applies them.

| Class | Argument | Default | Effect |
|---|---|---|---|
| CartPole | `sutton_barto_reward` | `False` | `True` gives 0 for each step and -1 for each step that ends the episode or follows its end. `False` gives +1 for each step up to the end of the episode. |
| Pendulum | `g` | `10.0` | Gravity. It is the default of the `physics.g` variation leaf. |
| MountainCar, MountainCarContinuous | `goal_velocity` | `0.0` | The episode ends when the car is at the flag with this velocity or more. On MountainCarContinuous, the step that ends the episode also gives the reward of 100. |

The `max_episode_steps` argument of every class is the time limit that `gymnasium.make` adds. An episode is truncated after this number of steps. `None` (default) keeps the limit of the registered Gymnasium id: 500 for CartPole and Acrobot, 200 for Pendulum and MountainCar, and 999 for MountainCarContinuous. The Gymnasium ids `CartPole-v0` and `CartPole-v1` differ only in this limit and in the reward threshold, so `CartPole-v0` is `snv.CartPole(max_episode_steps=200)`. stable-envs does not keep the reward threshold.

```python
# gymnasium.make("CartPole-v0", sutton_barto_reward=True)
with snv.CartPole(num_envs=8, device="cpu", max_episode_steps=200, sutton_barto_reward=True) as env:
    print(env.max_episode_steps, env.gymnasium_options)  # 200 {'sutton_barto_reward': True}
```

`reset` takes the reset options of the Gymnasium environment, with Gymnasium's names and defaults. These options set the bounds of the uniform distribution that gives the initial state. Every simulation backend applies them. Each option is one number for all rows, and it applies only to the reset that gets it. Other option names raise `ValueError`.

| Class | Options | Default | Effect |
|---|---|---|---|
| CartPole, Acrobot | `low`, `high` | `-0.05`, `0.05` (CartPole); `-0.1`, `0.1` (Acrobot) | The bounds of each initial state variable. |
| MountainCar, MountainCarContinuous | `low`, `high` | `-0.6`, `-0.4` | The bounds of the initial position. The initial velocity is 0. |
| Pendulum | `x_init`, `y_init` | `pi`, `1.0` | The initial angle is in [`-x_init`, `x_init`], and the initial angular velocity is in [`-y_init`, `y_init`]. |

```python
# gymnasium.make("Pendulum-v1").reset(seed=0, options={"x_init": 1.0, "y_init": 0.5})
with snv.Pendulum(num_envs=8, device="cpu") as env:
    state = env.reset(seed=0, options={"x_init": 1.0, "y_init": 0.5})
```

## Simulation

The `simulation_backend` argument selects how the batch steps:

| Value | Steps |
|---|---|
| `"auto"` (default) | on CPU, `"numba"` for CartPole and MountainCar. For the other classes, `"gym"` for small batches and `"numpy"` for large batches. On CUDA, `"torch"` |
| `"numpy"` | the whole batch in one NumPy operation on the host, with outputs moved to the environment device |
| `"numba"` | CartPole and MountainCar: the whole batch in one compiled call on the host, in place on the state |
| `"torch"` | the whole batch in one Torch operation on the environment device |
| `"gym"` | one Gymnasium environment per batch row |

`None` means `"auto"`. On CUDA, `"auto"` selects Torch at every batch size ([Physics backends](../performance-tuning.md#physics-backends)). On CPU, Acrobot and MountainCarContinuous step in Gymnasium below 4 and 8 environments, and in NumPy from these batch sizes. Pendulum steps in NumPy at every batch size. NumPy and Gymnasium steps give the same values, so this choice changes only the speed. On CUDA, `"numpy"`, `"numba"` and `"gym"` step on the host and move the outputs and the state of each step to the GPU in one copy.

Gymnasium resets each environment and owns its PCG64 random stream for every backend, so a seed gives the same initial states on every backend and device. NumPy and Numba steps give state, observations, rewards and episode flags equal to Gymnasium's steps. `env.simulation_backend` reports the selected backend.

On CUDA, `"torch"` keeps the [state](../terms.md#state) on the GPU. One Triton kernel steps the batch and a CUDA graph replays it, so a step reads nothing back to the host. A step of one action replays a graph that also writes the state and the outputs into one buffer. One copy of this buffer gives the whole result. A reset draws the initial states with Gymnasium on the host and copies them to the GPU in one copy. The step doesn't check the range of discrete actions, because that check would read back to the host, and an action out of range gives undefined dynamics.

```python
with snv.Acrobot(num_envs=256, simulation_backend="numpy", device="cpu") as env:
    print(env.simulation_backend)  # numpy
with snv.Acrobot(num_envs=256, simulation_backend="gym", device="cpu") as env:
    print(env.simulation_backend)  # gym
```

```python
# CUDA only
with snv.Acrobot(num_envs=64, device="cuda", simulation_backend="torch") as env:
    print(env.simulation_backend)  # torch
with snv.Acrobot(num_envs=64, device="cuda") as env:
    print(env.simulation_backend)  # torch
```

## Rendering

The renderer reimplements Gymnasium's pygame `gfxdraw` drawing and gives Gymnasium's frame for the same state. A fused Triton kernel draws the [frames](../terms.md#frame) on CUDA, and on CPU a Numba kernel draws the same primitive records in parallel and gives the same frames as the Triton kernel. The `classic` extra installs Numba. With `backend="auto"`, a CPU batch of fewer than 8 states with the default appearance draws with Gymnasium's renderer instead, which is faster at that size. Without Numba, the CPU path draws with Gymnasium's renderer (default appearance, when pygame is installed) or with the Torch reimplementation.

## State

The [state](../terms.md#state) folds its fields into one array for each dtype: `float64`, `int64` and `bool`. The arrays are the leaves of the state, under the key of the class, for example `cartpole`. `snv.get_field(state, name)` reads one field by name, and `snv.schema_of(state).names` lists them. The simulation variables come first in the `float64` array, for example `x`, `x_dot`, `theta` and `theta_dot` of CartPole. The other fields are `lifecycle/elapsed_steps`, the task fields under `task/`, the random number generator under `rng/` and the physical constants under `physics/`.

```python
with snv.CartPole(num_envs=4, device="cpu") as env:
    state = env.reset(seed=0)
    print(list(state.keys(True, True)))  # [('cartpole', 'float64'), ('cartpole', 'int64'), ('cartpole', 'bool')]
    print(snv.get_field(state, "theta").shape)  # torch.Size([4, 1])
```

## Variation

The `physics/` fields of the [state](../terms.md#state) hold the physical constants of each environment, for example gravity and masses, and the [variation](../terms.md#variation) can change them. Each class has `physics.*` leaves for these constants, a color leaf for each part of the scene and `rendering.antialias`. Pendulum's `arrow.color` sets the color of the torque arrow. Its default, black, gives Gymnasium's pixels.

`reset` samples and sets the `physics.*` leaves and the color leaves of each environment for one episode. `options["variation"]` names the leaves to sample. `"all"` names all of these leaves, and the name of a group, for example `"cart"`, `"flag"` or `"physics"`, names the leaves of that group. `options["variation_values"]` sets leaves to values for the batch or for each row. The variation leaves are `float32`, but the `physics/` fields keep the `float64` value that `variation_values` gives and the value of a constructor option. Thus `{"physics.dt": 0.04}` gives the trajectory of Gymnasium's Pendulum with `dt = 0.04`. The other physical constants are the `float32` values of their leaves. Each row samples from its own seed, and each leaf from its own stream of that seed, so a row with a seed gets the same values as in a reset of every row with that seed. `rendering.antialias` does not change at reset.

```python
with snv.MountainCar(num_envs=4, device="cpu") as env:
    env.reset(seed=0, options={"variation": ["all"]})
    env.reset(seed=1, options={"variation": ["flag"], "variation_values": {"car.color": [255, 0, 0]}})
```

## Classes

### CartPole

A pole stands on a cart that moves along a track, and the agent pushes the cart left or right to keep the pole upright. Action 0 pushes the cart to the left and action 1 pushes it to the right. The episode terminates when the pole angle is more than 12° from vertical or the cart leaves the track.

<!-- env: CartPole -->

### Pendulum

A pendulum hangs from a fixed pivot, and the agent applies a torque to swing it up and hold it upright. The task has no termination condition, and the reward penalizes the angle, the angular velocity and the torque.

<!-- env: Pendulum -->

### Acrobot

Acrobot is a chain of two links where only the joint between the links has an actuator. The three actions apply a torque of -1, 0 or +1, and the episode terminates when the free end rises above a target height.

<!-- env: Acrobot -->

### MountainCar

A car sits in a valley between two hills, and its engine is too weak to drive straight up the right hill. The car must swing back and forth to gain momentum. The three actions accelerate left, do nothing or accelerate right. The episode terminates when the car reaches the flag at position 0.5.

<!-- env: MountainCar -->

### MountainCarContinuous

This class has the same terrain as MountainCar, but the action is a continuous force in [-1, 1] and the flag is at position 0.45. The reward gives 100 at the goal and subtracts a cost for each action.

<!-- env: MountainCarContinuous -->

## Limitations

- Each class renders only at the native size of its Gymnasium renderer. Resize the output for a smaller frame.
- Torch steps agree with Gymnasium to rounding, not bit for bit: Torch computes `sin`, `cos` and powers with its own code.
