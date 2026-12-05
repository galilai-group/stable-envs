"""The environment registry: registration checks, lookup, metadata and family discovery."""

from __future__ import annotations

import importlib
import importlib.util
import math
import pkgutil
import re
import traceback
from typing import Any

from ._core.config import log as _log
from .env import (
    MEASURED_WITH_KEY,
    REFERENCE_VERSIONS_KEY,
    REQUIRED_VISUAL_FIDELITY,
    VISUAL_FIDELITY_MSE,
    Env,
    _check_reference_versions_shape,
)

#: Canonical Python class names are registry keys.
REGISTRY: dict[str, type[Env]] = {}
#: ``(class name pattern, reason)`` of source tasks that a family does not have as classes yet.
_UNSUPPORTED: list[tuple[re.Pattern, str]] = []


def refuse(pattern: str, reason: str) -> None:
    """Make a lookup of a class name that fully matches ``pattern`` raise NotImplementedError with ``reason``."""
    _UNSUPPORTED.append((re.compile(pattern), reason))


def unsupported_reason(name: str) -> str | None:
    """The reason that ``refuse`` gave for ``name``, or None."""
    return next((reason for pattern, reason in _UNSUPPORTED if pattern.fullmatch(name)), None)


def check_fidelity_declaration(cls: type[Env]) -> None:
    """Validate the ``visual_fidelity`` and version declarations of ``cls``.

    Raises:
        ValueError: If ``visual_fidelity`` lacks ``measured_at`` or a ``visual_note``, an MSE is
            negative, non-finite or above ``mse_max``, or a version field isn't a dict of versions.
    """
    vf = dict(getattr(cls, "visual_fidelity", {}) or {})
    # Version metadata is optional, but malformed declarations cannot identify a reference.
    if REFERENCE_VERSIONS_KEY in cls.__dict__ or getattr(cls, REFERENCE_VERSIONS_KEY, None):
        _check_reference_versions_shape(cls, REFERENCE_VERSIONS_KEY, getattr(cls, REFERENCE_VERSIONS_KEY))
    if REFERENCE_VERSIONS_KEY in vf:
        _check_reference_versions_shape(
            cls, f"visual_fidelity[{REFERENCE_VERSIONS_KEY!r}]", vf[REFERENCE_VERSIONS_KEY]
        )
    if MEASURED_WITH_KEY in vf:
        _check_reference_versions_shape(cls, f"visual_fidelity[{MEASURED_WITH_KEY!r}]", vf[MEASURED_WITH_KEY])
    if not vf:
        return
    missing = [k for k in REQUIRED_VISUAL_FIDELITY if k not in vf]
    if missing:
        raise ValueError(
            f"{cls.__name__} declares visual_fidelity without {missing}; the record carries the "
            f"measured agreement and how it was measured."
        )
    _check_mse_values(cls, vf)
    if not getattr(cls, "visual_note", ""):
        raise ValueError(
            f"{cls.__name__} declares visual_fidelity with no visual_note; the note states where and "
            f"why the frames differ from the source renderer."
        )


def _check_mse_values(cls: type[Env], vf: dict) -> None:
    mse = {k: vf[k] for k in VISUAL_FIDELITY_MSE if k in vf}
    for k, v in mse.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{cls.__name__}: visual_fidelity[{k!r}] = {v!r}; an MSE is a finite number >= 0.")
    worst = mse.get("mse_max")
    if worst is not None:
        over = [k for k in ("mse_mean", "mse_p95") if k in mse and mse[k] > worst]
        if over:
            raise ValueError(f"{cls.__name__}: visual_fidelity {over} exceed mse_max = {worst}.")


def register(cls: type[Env]) -> type[Env]:
    """Validate ``cls``, register it under its class name and return it; usable as a decorator.

    An unset ``domain`` defaults to ``DOMAIN`` or the family.

    Raises:
        ValueError: If another class has the same name or ``family`` is unset.
    """
    key = cls.__name__
    if key in REGISTRY and REGISTRY[key] is not cls:
        raise ValueError(
            f"env name collision: {key} is already registered by "
            f"{REGISTRY[key].__module__}; two classes cannot share a lookup key"
        )
    family = str(getattr(cls, "family", "") or "")
    if not family:
        raise ValueError(
            f"{key}: set family= as an explicit class attribute; it is not inferred from the "
            "module path. Example: family = 'dmcontrol'."
        )
    domain = str(getattr(cls, "domain", "") or "")
    if not domain and getattr(cls, "DOMAIN", ""):
        cls.domain = str(cls.DOMAIN)
    elif not domain:
        cls.domain = family
    check_fidelity_declaration(cls)
    REGISTRY[key] = cls
    return cls


def registry_table() -> list[dict[str, Any]]:
    """Return one metadata dict per registered class, sorted by name."""
    return [
        {
            "class_name": n,
            "name": n,
            "family": getattr(c, "family", "") or None,
            "domain": getattr(c, "domain", "") or None,
            "render_state_dim": (int(c.state_dim) or None) if isinstance(getattr(c, "state_dim", None), int) else None,
            "reference_id": getattr(c, "reference_id", None),
            "module": c.__module__,
        }
        for n, c in sorted(REGISTRY.items())
    ]


def format_registry(width: int = 34) -> str:
    """Return a text listing of registered classes with their reference IDs.

    Args:
        width: Width of the class-name column.
    """
    rows = registry_table()
    out = [f"{len(rows)} environments"]
    for r in rows:
        ref = r["reference_id"] or "-"
        out.append(f"  {r['name']:<{width}}{ref}")
    return "\n".join(out)


#: Class-name prefix -> (the import_errors key of the module that registers the class, the extra that installs it).
_FAMILY_PREFIXES = (
    ("DMC", "dmcontrol", "dmcontrol"),
    ("Fetch", "fetch", "robotics"),
    ("OGBCube", "ogbench", "ogbench-manipulation"),
    ("OGBScene", "ogbench", "ogbench-manipulation"),
    ("AntMaze", "ogbench", "ogbench"),
    ("HumanoidMaze", "ogbench", "ogbench"),
    ("PointMaze", "ogbench", "ogbench"),
    ("PyFlyt", "rocket_semantics", "rocket"),
    ("Craftax", "craftax", "craftax"),
    ("MiniWorld", "miniworld", "miniworld"),
    ("Roadster", "roadster", "roadster"),
    ("MSHuman", "mshuman", "mshuman"),
    ("PushT", "pusht_semantics", "pusht"),
)

#: Class name or family -> (extra, top-level modules the class imports when it is constructed). Only classes
#: that register without their extra are listed.
_EXTRA_MODULES = {
    "MountainCar": ("classic", ("pygame",)),
    "MountainCarContinuous": ("classic", ("pygame",)),
    "Pendulum": ("classic", ("pygame",)),
    "SimplePointMaze": ("navigation", ("matplotlib",)),
    "pusht": ("pusht", ("pymunk", "pygame", "cv2", "numba")),
    "fetch": ("robotics", ("gymnasium_robotics", "mujoco")),
    "OGBCube": ("ogbench-manipulation", ("ogbench", "mujoco", "dm_control")),
    "OGBScene": ("ogbench-manipulation", ("ogbench", "mujoco", "dm_control")),
    "ogbench": ("ogbench", ("ogbench", "mujoco")),
    "pyflyt": ("rocket", ("PyFlyt", "pybullet", "numba", "scipy")),
}


def missing_extra(name: str) -> str | None:
    """Return the extra that the registered class ``name`` needs and that is not installed, or None."""
    cls = _resolve(name)
    need = _EXTRA_MODULES.get(name) or _EXTRA_MODULES.get(getattr(cls, "family", "") or "")
    if need is None:
        return None
    extra, modules = need
    return extra if any(importlib.util.find_spec(m) is None for m in modules) else None


def _resolve(name: str) -> type[Env]:
    cls = REGISTRY.get(name)
    if cls is not None:
        return cls
    reason = unsupported_reason(name)
    if reason is not None:
        raise NotImplementedError(f"{name} is not available: {reason}")
    for prefix, module, extra in _FAMILY_PREFIXES:
        if name.startswith(prefix) and module in _IMPORT_ERRORS:
            raise KeyError(
                f"{name} is not registered: its family did not import ({_IMPORT_ERRORS[module]}). "
                f"Install it with: pip install 'stable-envs[{extra}]'. `stable-envs doctor` checks every family."
            )
    raise KeyError(f"unknown env {name!r}; known: {sorted(REGISTRY)}")


def make(name: str, **kwargs) -> Env:
    """Construct an environment by class name; ``stable_envs.make`` calls this.

    Args:
        name: Registered class name.
        **kwargs: Forwarded to the constructor.
    """
    return _resolve(name)(**kwargs)


def info(name: str) -> dict[str, Any]:
    """Return class metadata for ``name`` without constructing an environment.

    Dimensions that depend on the instance are None.

    Args:
        name: Registered class name, such as ``"CartPole"``.

    Returns:
        A dict with keys such as ``class_name``, ``family``, ``domain``, ``reference_id``,
        ``default_size``, ``action_dim``, ``has_dynamics`` and ``requires_cuda``.

    Raises:
        KeyError: If ``name`` is not registered.
    """
    cls = _resolve(name)
    dim = getattr(cls, "state_dim", None)
    render_dim = int(dim) if isinstance(dim, int) and dim else None
    return {
        "class_name": cls.__name__,
        "id": getattr(cls, "name", "") or cls.__name__,
        "class": cls,
        "module": cls.__module__,
        "family": getattr(cls, "family", "") or None,
        "domain": getattr(cls, "domain", "") or None,
        "render_state_dim": render_dim,
        "render_state_names": list(getattr(cls, "state_names", ()) or ()),
        "default_size": getattr(cls, "default_size", None),
        "native_size": getattr(cls, "native_size", None),
        "reference_id": getattr(cls, "reference_id", None),
        "action_dim": getattr(cls, "action_dim", None),
        "has_dynamics": getattr(cls, "_step", None) is not Env._step,
        "requires_cuda": bool(getattr(cls, "requires_cuda", False)),
    }


def list_envs(family: str | None = None, domain: str | None = None) -> list[str]:
    """Return sorted registered class names, optionally filtered by family or domain.

    A family whose module failed to import registers no classes; see ``import_errors``.

    Args:
        family: Keep only this family, such as ``"ogbench"``.
        domain: Keep only this domain, such as ``"pointmaze"``.
    """
    names = sorted(REGISTRY)
    if family is not None:
        names = [n for n in names if REGISTRY[n].family == family]
    if domain is not None:
        names = [n for n in names if REGISTRY[n].domain == domain]
    return names


def list_families() -> list[str]:
    """Return sorted family IDs with at least one registered class."""
    return sorted({c.family for c in REGISTRY.values() if c.family})


#: module name -> the exception that stopped it importing
_IMPORT_ERRORS: dict[str, str] = {}
_DISCOVERED = False
_DISCOVERING = False
#: (module, message) pairs already logged.
_LOGGED: set[tuple[str, str]] = set()

_GL_PATHS = ("/OpenGL/", "/mujoco/egl/", "/mujoco/osmesa/", "/pyglet/")


def _log_once(level: str, mod_name: str, message: str) -> None:
    if (mod_name, message) not in _LOGGED:
        _LOGGED.add((mod_name, message))
        _log(level, message)


def _gl_library_error(e: BaseException) -> bool:
    """Whether ``e`` was raised inside PyOpenGL, MuJoCo's GL backends or pyglet: a missing GL library."""
    files = [frame.f_code.co_filename.replace("\\", "/") for frame, _ in traceback.walk_tb(e.__traceback__)]
    return any(part in name for name in files for part in _GL_PATHS)


def _extra_not_installed(error_key: str) -> str | None:
    """The extra of the family under ``error_key`` when some of its distributions are not installed."""
    from .doctor import FAMILIES, missing_requirements

    fam = next((f for f in FAMILIES if error_key in f.modules), None)
    if fam is None or not fam.extra:
        return None
    return fam.extra if missing_requirements(fam.extra) else None


def _import_env_module(mod_name: str, error_key: str) -> None:
    """Import a family module, recording an ImportError or any other exception under ``error_key``."""
    try:
        importlib.import_module(f"stable_envs.envs.{mod_name}")
    except (ImportError, ModuleNotFoundError) as e:
        _IMPORT_ERRORS[error_key] = f"{type(e).__name__}: {e}"
        _log_once(
            "DEBUG", mod_name, f"stable_envs.envs.{mod_name} did not import (missing extra): {type(e).__name__}: {e}"
        )
    except Exception as e:  # noqa: BLE001 — recorded, never fatal
        error = f"{type(e).__name__}: {e}"
        extra = _extra_not_installed(error_key)
        if extra is not None:
            _IMPORT_ERRORS[error_key] = error
            _log_once(
                "DEBUG",
                mod_name,
                f"stable_envs.envs.{mod_name} did not import (the {extra} extra is not installed): {error}",
            )
        elif _gl_library_error(e):
            from ._core.mujoco_gl import NO_RENDERER_FIX

            _IMPORT_ERRORS[error_key] = f"{error} (no usable OpenGL library)"
            _log_once(
                "INFO",
                mod_name,
                f"stable_envs.envs.{mod_name} did not import: no usable OpenGL library ({error}). {NO_RENDERER_FIX}",
            )
        else:
            _IMPORT_ERRORS[error_key] = f"{error} (unexpected; this is not an optional-dependency miss)"
            _log_once(
                "WARNING",
                mod_name,
                f"stable_envs.envs.{mod_name} did not import (unexpected, not an optional-dep miss): {error}",
            )


def _require_extra(what: str, extra: str, *modules: str) -> None:
    """Raise ``ModuleNotFoundError`` naming ``extra`` when one of the top-level ``modules`` is not installed.

    ``name`` is the missing module, so callers that skip on a missing optional dependency keep working.
    """
    for module in modules:
        if importlib.util.find_spec(module) is None:
            raise ModuleNotFoundError(
                f"{what} needs the {extra} extra ({module} is not installed): pip install 'stable-envs[{extra}]'",
                name=module,
            )


def discover(force: bool = False) -> dict[str, str]:
    """Import every public module of ``stable_envs.envs`` and return the import failures.

    ``import stable_envs`` runs this once.

    Args:
        force: Import the modules again even if discovery already ran.

    Returns:
        ``{module name: "<ExceptionType>: <message>"}``, the same as ``import_errors``.
    """
    global _DISCOVERED, _DISCOVERING
    # Importing stable_envs.envs calls discover again; that inner call returns at once.
    if _DISCOVERING or (_DISCOVERED and not force):
        return dict(_IMPORT_ERRORS)
    from ._core.mujoco_gl import configure_mujoco_gl

    _DISCOVERING = True
    try:
        configure_mujoco_gl()
        pkg = importlib.import_module("stable_envs.envs")
        for mod in pkgutil.iter_modules(pkg.__path__):
            if mod.name.startswith("_"):
                continue
            _import_env_module(mod.name, mod.name)
    finally:
        _DISCOVERING = False
    _DISCOVERED = True
    return dict(_IMPORT_ERRORS)


def import_errors() -> dict[str, str]:
    """Return ``{module name: "<ExceptionType>: <message>"}`` for env modules that didn't import."""
    return dict(_IMPORT_ERRORS)


__all__ = [
    "REGISTRY",
    "check_fidelity_declaration",
    "discover",
    "format_registry",
    "import_errors",
    "info",
    "list_envs",
    "list_families",
    "make",
    "register",
    "registry_table",
]
