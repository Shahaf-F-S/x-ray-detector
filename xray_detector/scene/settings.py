"""Scene settings files: what generated passages contain, written as TOML (or JSON).

A settings file overrides any field of `RandomizationConfig` (`scene/randomizer.py`); whatever it leaves out keeps
its default. A table of weights (vehicle types, weapon kinds, ...) replaces the default table as a whole, and its
weights are relative: they need not sum to one. `python -m xray_detector settings --out scenes.toml` writes every
setting with its default value as a starting point, and `python -m xray_detector catalog` lists the vehicle models,
bodies and threat models to choose from.

    vehicle_models = ["toyota_camry_2012", "ford_explorer_2003"]
    bodies = [3, 17, 42]

    [threats]            # probability that a passage carries each class
    hidden_person = 0.5
    weapon = 0.2
    explosive = 0.2

    [shielding]          # lead covers: share of weapons and explosives shielded, and lead decoys
    given_threat = 0.5

    [explosive_kinds]    # relative weights
    pipe_bomb = 2
    gunpowder = 1
"""

import difflib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final

from xray_detector.scene.assets.catalog import ANATOMY_FAMILY, AssetCatalog
from xray_detector.scene.randomizer import RandomizationConfig

JSON_SUFFIX: Final = ".json"
MAX_SUGGESTIONS: Final = 3
SECTION_NOTES: Final = {
    "threats": "Probability that a passage carries each class; additional_item adds more of the same class",
    "shielding": "Lead covers: share of weapons and explosives shielded (case_share of them in a lead-lined case, "
    "the rest under a lead sheet) and the rate of lead decoys with nothing behind them",
    "vehicle_types": "Relative weights of the vehicle types (ignored when vehicle_models is set)",
    "weapon_kinds": "Relative weights of the weapon kinds",
    "explosive_kinds": "Relative weights of the explosive kinds",
    "clutter_kinds": "Relative weights of the benign cargo, look-alike goods included",
    "zone_weights": "Where each class is hidden (relative weights per concealment zone)",
}
"""Comments written above the sections of the template."""
HEADER: Final = """# Scene settings for `python -m xray_detector generate --settings <this file>`.
# Every setting below is at its default; delete what you do not change. Weights are relative.
# vehicle_models: converted keys or ids (python -m xray_detector catalog), empty = every model of vehicle_types.
# bodies: catalogue body numbers, empty = the split's own bodies.
"""


class SettingsError(ValueError):
    """A settings file names a setting that does not exist, or gives one a value of the wrong kind."""


def load_scene_settings(path: str | Path) -> RandomizationConfig:
    """The scene configuration of a TOML or JSON settings file (defaults for whatever it leaves out)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    values = json.loads(text) if path.suffix.lower() == JSON_SUFFIX else tomllib.loads(text)
    return scene_settings(values)


def scene_settings(values: Mapping[str, Any], base: RandomizationConfig | None = None) -> RandomizationConfig:
    """`base` (default: the defaults) with the settings of a parsed settings file applied and checked."""
    config = _convert(values, default=base or RandomizationConfig(), path="")
    _check(config)
    return config


def _check(config: RandomizationConfig) -> None:
    count = AssetCatalog().count(ANATOMY_FAMILY)
    outside = [b for b in config.bodies if not 0 <= b < count]

    if outside:
        raise SettingsError(f"bodies: {outside} are not catalogue bodies (0 to {count - 1})")

    if any(not isinstance(m, str) for m in config.vehicle_models):
        raise SettingsError("vehicle_models: give model keys or ids as strings")


def _convert(value: Any, default: Any, path: str) -> Any:
    """`value` from a settings file, converted to the type of the setting's `default`."""

    if is_dataclass(default):
        return _dataclass(value, default=default, path=path)

    if isinstance(default, Mapping):
        return _mapping(value, default=default, path=path)

    if isinstance(default, tuple):
        return _sequence(value, default=default, path=path)

    if isinstance(default, Enum):
        return _enum(type(default), text=value, path=path)

    return _scalar(value, default=default, path=path)


def _dataclass(value: Any, default: Any, path: str) -> Any:
    if not isinstance(value, Mapping):
        raise SettingsError(f"{path}: expected a table of settings, got {value!r}")

    names = {f.name for f in fields(default)}
    changes = {}

    for key, item in value.items():
        if key not in names:
            raise SettingsError(_unknown(f"{path}{key}", key=key, valid=names))

        current = getattr(default, key)

        if current is not None and is_dataclass(current) and item is False:
            changes[key] = None  # `variation = false` turns an optional part off.
            continue

        changes[key] = _convert(item, default=current, path=f"{path}{key}.")

    return replace(default, **changes)


def _mapping(value: Any, default: Mapping, path: str) -> dict:
    if not isinstance(value, Mapping):
        raise SettingsError(f"{path.rstrip('.')}: expected a table, got {value!r}")

    by_text = {enum_text(k) if isinstance(k, Enum) else str(k): k for k in default}
    converted = {}

    for key, item in value.items():
        if by_text and key not in by_text:
            raise SettingsError(_unknown(f"{path}{key}", key=str(key), valid=set(by_text)))

        member = by_text.get(key, key)
        converted[member] = _convert(item, default=default.get(member), path=f"{path}{key}.")

    return converted


def _sequence(value: Any, default: tuple, path: str) -> tuple:
    if not isinstance(value, list | tuple):
        raise SettingsError(f"{path.rstrip('.')}: expected a list, got {value!r}")

    if not default:
        return tuple(value)

    return tuple(_convert(item, default=default[0], path=path) for item in value)


def _scalar(value: Any, default: Any, path: str) -> Any:
    name = path.rstrip(".")

    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise SettingsError(f"{name}: expected true or false, got {value!r}")

        return value

    if isinstance(default, int | float):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SettingsError(f"{name}: expected a number, got {value!r}")

        if isinstance(default, float):
            return float(value)

        if not float(value).is_integer():
            raise SettingsError(f"{name}: expected a whole number, got {value!r}")

        return int(value)

    if isinstance(default, str) and not isinstance(value, str):
        raise SettingsError(f"{name}: expected text, got {value!r}")

    return value


def enum_text(member: Enum) -> str:
    """How a settings file names an enum member: its value when that is text, otherwise its lower-case name."""
    return member.value if isinstance(member.value, str) else member.name.lower()


def _enum(enum_type: type[Enum], text: Any, path: str) -> Enum:
    by_text = {enum_text(m): m for m in enum_type}

    if text not in by_text:
        raise SettingsError(_unknown(f"{path}{text}", key=str(text), valid=set(by_text)))

    return by_text[text]


def _unknown(name: str, key: str, valid: set[str]) -> str:
    close = difflib.get_close_matches(key, sorted(valid), n=MAX_SUGGESTIONS)
    hint = f" Did you mean {' or '.join(close)}?" if close else ""
    return f"{name.rstrip('.')}: unknown setting.{hint} Valid: {', '.join(sorted(valid))}"


def settings_template(config: RandomizationConfig | None = None) -> str:
    """Every setting of `config` (default: the defaults) as a TOML settings file."""
    config = config or RandomizationConfig()
    lines = [HEADER]
    tables = []

    for f in fields(config):
        value = getattr(config, f.name)

        if is_dataclass(value) or isinstance(value, Mapping):
            tables.append((f.name, value))

        elif value is not None:
            lines.append(f"{f.name} = {_toml(value)}")

    for name, value in tables:
        _table(lines, name=name, value=value)

    return "\n".join(lines) + "\n"


def _table(lines: list[str], name: str, value: Any) -> None:
    """A TOML table (and its sub-tables) for a nested setting."""
    items = (
        {f.name: getattr(value, f.name) for f in fields(value)}
        if is_dataclass(value)
        else {enum_text(k) if isinstance(k, Enum) else str(k): v for k, v in value.items()}
    )
    nested = {k: v for k, v in items.items() if is_dataclass(v) or isinstance(v, Mapping)}
    lines.append("")

    if name in SECTION_NOTES:
        lines.append(f"# {SECTION_NOTES[name]}")

    lines.append(f"[{name}]")

    for key, item in items.items():
        if key not in nested and item is not None:
            lines.append(f"{key} = {_toml(item)}")

    for key, item in nested.items():
        _table(lines, name=f"{name}.{key}", value=item)


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, Enum):
        return json.dumps(enum_text(value))

    if isinstance(value, str):
        return json.dumps(value)

    if isinstance(value, tuple | list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"

    return repr(value)
