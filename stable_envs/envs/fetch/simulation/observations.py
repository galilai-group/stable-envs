import numpy as np
from gymnasium_robotics.envs.fetch.pick_and_place import MujocoFetchPickAndPlaceEnv
from gymnasium_robotics.envs.fetch.push import MujocoFetchPushEnv
from gymnasium_robotics.envs.fetch.reach import MujocoFetchReachEnv
from gymnasium_robotics.envs.fetch.slide import MujocoFetchSlideEnv
from gymnasium_robotics.utils import rotations


class _CachedObservations:
    """Cache topology and Jacobian workspace per simulator instance.

    Read positions, velocities and timestep afresh. Replacing the model invalidates
    topology; the upstream observation builder assembles the returned fields.
    """

    def generate_mujoco_observations(self):
        model, data = self.model, self.data
        if getattr(self, "_observation_model", None) is not model:
            # Upstream robot_get_obs filters in model order and the caller uses
            # only its final two scalar joints. Derive those addresses once.
            names = [n for n in self._model_names.joint_names if n.startswith("robot")][-2:]
            joints = [self._model_names.joint_name2id[n] for n in names]
            if len(joints) != 2 or any(int(model.jnt_type[j]) not in (2, 3) for j in joints):
                raise ValueError("Fetch observation cache requires two scalar gripper joints")
            self._finger_qpos = model.jnt_qposadr[joints].copy()
            self._finger_qvel = model.jnt_dofadr[joints].copy()
            self._grip_site = self._model_names.site_name2id["robot0:grip"]
            self._object_site = self._model_names.site_name2id["object0"] if self.has_object else None
            self._grip_jac = np.zeros((3, model.nv))
            self._object_jacp = np.zeros((3, model.nv))
            self._object_jacr = np.zeros((3, model.nv))
            self._observation_model = model

        # Read mutable model parameters and data every call. Reset/set_state and
        # mass/timestep variations must never leave cached simulation values.
        dt = self.n_substeps * model.opt.timestep
        grip_pos = data.site_xpos[self._grip_site]
        self._grip_jac.fill(0)
        self._mujoco.mj_jacSite(model, data, self._grip_jac, None, self._grip_site)
        grip_velp = (self._grip_jac @ data.qvel) * dt
        gripper_state = data.qpos[self._finger_qpos]
        gripper_vel = data.qvel[self._finger_qvel] * dt

        if self.has_object:
            object_pos = data.site_xpos[self._object_site]
            object_rot = rotations.mat2euler(data.site_xmat[self._object_site].reshape(3, 3))
            self._object_jacp.fill(0)
            self._object_jacr.fill(0)
            self._mujoco.mj_jacSite(model, data, self._object_jacp, self._object_jacr, self._object_site)
            object_velp = (self._object_jacp @ data.qvel) * dt
            object_velr = (self._object_jacr @ data.qvel) * dt
            object_rel_pos = object_pos - grip_pos
            object_velp -= grip_velp
        else:
            object_pos = object_rot = object_velp = object_velr = object_rel_pos = np.zeros(0)
        return (
            grip_pos,
            object_pos,
            object_rel_pos,
            gripper_state,
            object_rot,
            object_velp,
            object_velr,
            grip_velp,
            gripper_vel,
        )


class FetchPickAndPlace(_CachedObservations, MujocoFetchPickAndPlaceEnv):
    pass


class FetchReach(_CachedObservations, MujocoFetchReachEnv):
    pass


class FetchPush(_CachedObservations, MujocoFetchPushEnv):
    pass


class FetchSlide(_CachedObservations, MujocoFetchSlideEnv):
    pass


#: Data fields that the observation reads after a step: the sites, and the inputs of ``mj_jacSite``.
OBSERVATION_FIELDS = ("site_xpos", "site_xmat", "cdof", "subtree_com")


class ObservationLayout:
    """Addresses of one Fetch model that gymnasium-robotics' ``_get_obs`` reads."""

    def __init__(self, model, has_object: bool, n_substeps: int):
        import mujoco

        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(model.njnt)]
        joints = [j for j, name in enumerate(names) if name.startswith("robot")][-2:]
        self.model, self.has_object = model, bool(has_object)
        self.dt = n_substeps * model.opt.timestep
        self.finger_qpos = model.jnt_qposadr[joints].copy()
        self.finger_qvel = model.jnt_dofadr[joints].copy()
        self.grip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot0:grip")
        self.object_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "object0") if has_object else None
        self.width = 25 if has_object else 10
        self.scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def chain(self, site: int) -> tuple[np.ndarray, int]:
        """The dofs that move ``site`` as an ``(nv,)`` bool mask, and the root body of ``site``.

        ``mj_jacSite`` measures the site from the subtree center of mass of that root body.
        """
        m = self.model
        body = int(m.site_bodyid[site])
        root = int(m.body_rootid[body])
        while body and not m.body_dofnum[body]:
            body = int(m.body_parentid[body])
        mask = np.zeros(m.nv, bool)
        dof = int(m.body_dofadr[body] + m.body_dofnum[body] - 1) if body else -1
        while dof >= 0:
            mask[dof] = True
            dof = int(m.dof_parentid[dof])
        return mask, root


def _mat2euler(xmat):
    """``rotations.mat2euler`` of ``(N, 9)`` matrices, on contiguous columns.

    Each element takes the same NumPy loop as the source's call on one matrix, so the angles are the same bits.
    """

    def m(i, j):
        return np.ascontiguousarray(xmat[:, 3 * i + j])

    cy = np.sqrt(m(2, 2) * m(2, 2) + m(1, 2) * m(1, 2))
    condition = cy > rotations._EPS4
    euler = np.empty((len(xmat), 3))
    euler[:, 2] = np.where(condition, -np.arctan2(m(0, 1), m(0, 0)), -np.arctan2(-m(1, 0), m(1, 1)))
    euler[:, 1] = np.where(condition, -np.arctan2(-m(0, 2), cy), -np.arctan2(-m(0, 2), cy))
    euler[:, 0] = np.where(condition, -np.arctan2(m(1, 2), m(2, 2)), 0.0)
    return euler


def observe(layout: ObservationLayout, site_xpos, site_xmat, cdof, subtree_com, qpos, qvel):
    """gymnasium-robotics' ``observation`` and ``achieved_goal`` of N environments, as ``(N, width)`` and ``(N, 3)``.

    The inputs are ``(N, ...)`` float64 data fields after the source's last kinematics. Each environment's site
    Jacobians come from ``mj_jacSite`` and multiply its velocities as the source does, so the values are the
    source's bits.
    """
    import mujoco

    n, d, dt = len(qpos), layout.scratch, layout.dt
    sites = [layout.grip_site] + ([layout.object_site] if layout.has_object else [])
    velp = np.empty((len(sites), n, 3))
    velr = np.empty((n, 3))
    jacp, jacr = layout._jacp, layout._jacr
    for i in range(n):
        d.site_xpos[:] = site_xpos[i]
        d.cdof[:] = cdof[i]
        d.subtree_com[:] = subtree_com[i]
        d.qvel[:] = qvel[i]
        for k, site in enumerate(sites):
            jacp.fill(0)
            if k:
                jacr.fill(0)
                mujoco.mj_jacSite(layout.model, d, jacp, jacr, site)
                velr[i] = jacr @ d.qvel
            else:
                mujoco.mj_jacSite(layout.model, d, jacp, None, site)
            velp[k, i] = jacp @ d.qvel
    grip_pos = site_xpos[:, layout.grip_site]
    grip_velp = velp[0] * dt
    gripper_state = qpos[:, layout.finger_qpos]
    gripper_vel = qvel[:, layout.finger_qvel] * dt
    if not layout.has_object:
        return np.concatenate([grip_pos, gripper_state, grip_velp, gripper_vel], 1), grip_pos.copy()
    object_pos = site_xpos[:, layout.object_site]
    object_rot = _mat2euler(site_xmat[:, layout.object_site].reshape(n, 9))
    object_velp = velp[1] * dt - grip_velp
    object_velr = velr * dt
    parts = [grip_pos, object_pos, object_pos - grip_pos, gripper_state, object_rot, object_velp, object_velr]
    return np.concatenate([*parts, grip_velp, gripper_vel], 1), object_pos.copy()


def state_observations(layout: ObservationLayout, qpos, qvel, elapsed, forwarded: bool):
    """``observe`` of State rows: the kinematics of each row computed again from its positions.

    ``forwarded`` says that the task runs ``mj_forward`` after its substeps (the tasks with a blocked gripper), so
    the source's kinematics are those of the State's positions. Otherwise a stepped row (``elapsed > 0``) has the
    kinematics of the last substep's start, and the positions before that substep come from integrating the
    State's positions back by one timestep, which equals them up to rounding.
    """
    import mujoco

    m, n = layout.model, len(qpos)
    d = mujoco.MjData(m)
    fields = {name: np.empty((n, *getattr(d, name).shape)) for name in OBSERVATION_FIELDS}
    for i in range(n):
        d.qpos[:] = qpos[i]
        if not forwarded and elapsed[i] > 0:
            mujoco.mj_integratePos(m, d.qpos, qvel[i], -m.opt.timestep)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        for name, rows in fields.items():
            rows[i] = getattr(d, name)
    return observe(layout, *(fields[name] for name in OBSERVATION_FIELDS), qpos, qvel)


TASK_CLASSES = {"PickAndPlace": FetchPickAndPlace, "Reach": FetchReach, "Push": FetchPush, "Slide": FetchSlide}
