"""Registration and automatic discovery of methods.

Every file in the stage folders (sample, preprocessing, ...) is imported once at start;
@register("name") files the class under its stage. config.yaml selects methods by that name.
"""

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable

from .config import Config
from .step import (Detector, Evaluator, Filter, FrameDetector, LabelStep, Labeler, MaskStep, Plot,
                   RoiDetector, ScaleDetector, Step)

STAGE_PACKAGES = ("sample", "preprocessing", "detection", "postprocessing", "evaluation", "plots")

# base class -> stage key as used in config.yaml
STAGES: dict[type[Step], str] = {
    RoiDetector: "sample.roi",
    ScaleDetector: "sample.scale",
    FrameDetector: "sample.frame",
    Filter: "preprocessing",
    Detector: "detection",
    MaskStep: "postprocessing.mask_steps",
    Labeler: "postprocessing.labeling",
    LabelStep: "postprocessing.label_steps",
    Evaluator: "evaluation",
    Plot: "plots",
}

_methods: dict[str, dict[str, type[Step]]] = {stage: {} for stage in STAGES.values()}
_discovered = False


@dataclass(frozen=True)
class MethodInfo:
    """Description of one registered method, returned by list_methods()."""

    name: str
    stage: str
    description: str            # first line of the class docstring
    params: dict[str, str]      # parameter name -> description
    tileable: bool
    tile_overlap_px: int
    gpu: bool                   # has a GPU path
    choices: dict[str, list[str] | Callable[[dict], list[str]]]   # parameter name -> allowed values, or a
                                    # function of the module's config entry giving them (e.g. files of a folder)
    image_params: set[str]      # parameters that may differ per image
    config_only: set[str]       # parameters set in config.yaml only (no field in the launcher)
    title: str                  # display name (Step.title, else from the name)
    labels: dict[str, str]      # parameter name -> display label (Step.labels, else from the name)
    launcher_on: bool           # launcher: switched on by default (Step.launcher_on)


def register(name: str):
    """Class decorator: register a method under `name` in the stage of its base class."""

    def decorator(cls: type[Step]) -> type[Step]:
        stage = stage_of(cls)
        if name in _methods[stage]:
            raise ValueError(f"{stage} method '{name}' registered twice: "
                             f"{_methods[stage][name].__module__} and {cls.__module__}")
        cls.name = name
        _methods[stage][name] = cls
        return cls

    return decorator


def stage_of(cls: type[Step]) -> str:
    for base, stage in STAGES.items():
        if issubclass(cls, base):
            return stage
    raise TypeError(f"{cls.__name__} does not derive from a stage base class ({', '.join(b.__name__ for b in STAGES)})")


def discover() -> None:
    """Import every module of the stage packages once, so that all @register calls run."""
    global _discovered
    if _discovered:
        return
    for package_name in STAGE_PACKAGES:
        package = importlib.import_module(f"pore_detection.{package_name}")
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package.__name__}.{module.name}")
    _discovered = True


def method_class(stage: str, name: str) -> type[Step] | None:
    """The class registered under `name` (not instantiated), None if unknown."""
    discover()
    return _methods[stage].get(name)


def create(stage: str, entry: Config) -> Step:
    """Instantiate the method selected by a config entry ({name: ..., <params>})."""
    discover()
    params = entry.to_dict()
    name = params.pop("name")
    try:
        cls = _methods[stage][name]
    except KeyError:
        raise ValueError(f"unknown {stage} method '{name}' "
                         f"(available: {', '.join(sorted(_methods[stage])) or 'none'})") from None
    return cls(**params)


def display_name(key: str) -> str:
    """Readable form of a method or parameter name: "stress_fields_dir" -> "Stress fields dir"."""
    text = key.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def list_methods() -> dict[str, list[MethodInfo]]:
    """All registered methods per stage."""
    discover()
    return {
        stage: [
            MethodInfo(
                name=name,
                stage=stage,
                description=(cls.__doc__ or "").strip().split("\n")[0],
                params=dict(cls.params),
                tileable=cls.tileable,
                tile_overlap_px=cls.tile_overlap_px,
                gpu=hasattr(cls, "process_gpu") or hasattr(cls, "detect_gpu"),
                choices={key: values if callable(values) else list(values) for key, values in cls.choices.items()},
                image_params=set(cls.image_params),
                config_only=set(cls.config_only),
                title=cls.title or display_name(name),
                labels={key: cls.labels.get(key) or display_name(key) for key in cls.params},
                launcher_on=cls.launcher_on,
            )
            for name, cls in sorted(methods.items())
        ]
        for stage, methods in _methods.items()
    }
