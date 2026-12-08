"""Load and check the intent/slot ontology (configs/ontology.yaml).

The ontology is the single source of truth for labels and canonical slot values. Loading it
fails loudly on structural problems (unknown slots in an intent, a synonym mapped to two
canonical values, ...) so annotation errors cannot silently enter the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from fashion_nlu.paths import DEFAULT_ONTOLOGY_PATH

VALUE_TYPES = {"categorical", "price", "ordinal", "relative"}
ROLES = {"base", "target"}


class OntologyError(ValueError):
    """Raised when the ontology file is structurally invalid."""


def lexical_key(surface: str) -> str:
    """Key used to match surface strings against synonym lists (case/space-insensitive)."""
    return " ".join(surface.lower().replace("’", "'").split())


@dataclass(frozen=True)
class IntentDef:
    name: str
    description: str
    allowed_slots: tuple[str, ...]


@dataclass(frozen=True)
class SlotDef:
    name: str
    description: str
    value_type: str
    values: dict[str, tuple[str, ...]] = field(default_factory=dict)
    relative_values: dict[str, tuple[str, ...]] = field(default_factory=dict)
    roles: tuple[str, ...] = ()
    numeric_allowed: bool = False

    @property
    def canonical_values(self) -> set[str]:
        """All canonical values (absolute and relative)."""
        return set(self.values) | set(self.relative_values)


@dataclass(frozen=True)
class Ontology:
    version: str
    default_currency: str
    intents: dict[str, IntentDef]
    slots: dict[str, SlotDef]
    ordinals: dict[str, int]
    currencies: dict[str, tuple[str, ...]]
    # slot name -> {lexical key of synonym -> canonical value}
    synonym_index: dict[str, dict[str, str]]
    # lexical key of currency synonym -> currency code
    currency_index: dict[str, str]

    @property
    def intent_names(self) -> list[str]:
        return list(self.intents)

    @property
    def slot_names(self) -> list[str]:
        return list(self.slots)

    def bio_labels(self) -> list[str]:
        """Tag inventory for BIO sequence labelling: 'O' first, then B-/I- per slot."""
        labels = ["O"]
        for slot in self.slots:
            labels += [f"B-{slot}", f"I-{slot}"]
        return labels


def _as_tuple(items: Any, where: str) -> tuple[str, ...]:
    if items is None:
        return ()
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise OntologyError(f"{where}: expected a list of strings")
    return tuple(items)


def _parse_value_map(raw: Any, where: str) -> dict[str, tuple[str, ...]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise OntologyError(f"{where}: expected a mapping of canonical value -> synonyms")
    return {str(k): _as_tuple(v, f"{where}.{k}") for k, v in raw.items()}


def _build_synonym_index(slot: SlotDef) -> dict[str, str]:
    index: dict[str, str] = {}
    for canon, synonyms in list(slot.values.items()) + list(slot.relative_values.items()):
        # The canonical value itself is always an accepted surface form.
        for surface in (canon, *synonyms):
            key = lexical_key(surface)
            previous = index.get(key)
            if previous is not None and previous != canon:
                raise OntologyError(
                    f"slot {slot.name}: synonym '{surface}' maps to both '{previous}' and '{canon}'"
                )
            index[key] = canon
    return index


def load_ontology(path: str | Path | None = None) -> Ontology:
    """Parse and validate an ontology YAML file."""
    path = Path(path) if path is not None else DEFAULT_ONTOLOGY_PATH
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise OntologyError(f"{path}: top level must be a mapping")
    for key in ("version", "intents", "slots"):
        if key not in raw:
            raise OntologyError(f"{path}: missing required key '{key}'")

    slots: dict[str, SlotDef] = {}
    for name, spec in raw["slots"].items():
        spec = spec or {}
        value_type = spec.get("value_type")
        if value_type not in VALUE_TYPES:
            raise OntologyError(f"slot {name}: value_type must be one of {sorted(VALUE_TYPES)}")
        roles = _as_tuple(spec.get("roles"), f"slot {name}.roles")
        if not set(roles) <= ROLES:
            raise OntologyError(f"slot {name}: roles must be a subset of {sorted(ROLES)}")
        slot = SlotDef(
            name=name,
            description=str(spec.get("description", "")),
            value_type=value_type,
            values=_parse_value_map(spec.get("values"), f"slot {name}.values"),
            relative_values=_parse_value_map(spec.get("relative_values"), f"slot {name}.relative_values"),
            roles=roles,
            numeric_allowed=bool(spec.get("numeric_allowed", False)),
        )
        if value_type in {"categorical", "relative"} and not slot.values:
            raise OntologyError(f"slot {name}: {value_type} slots need a non-empty 'values' mapping")
        slots[name] = slot

    intents: dict[str, IntentDef] = {}
    for name, spec in raw["intents"].items():
        spec = spec or {}
        allowed = _as_tuple(spec.get("allowed_slots"), f"intent {name}.allowed_slots")
        unknown = [s for s in allowed if s not in slots]
        if unknown:
            raise OntologyError(f"intent {name}: unknown slots in allowed_slots: {unknown}")
        intents[name] = IntentDef(name=name, description=str(spec.get("description", "")), allowed_slots=allowed)

    ordinals = {lexical_key(k): int(v) for k, v in (raw.get("ordinals") or {}).items()}
    if any(v == 0 for v in ordinals.values()):
        raise OntologyError("ordinals: 0 is not a valid position (positions are 1-based, negatives count from the end)")

    currencies = {code: _as_tuple(syns, f"currencies.{code}") for code, syns in (raw.get("currencies") or {}).items()}
    currency_index: dict[str, str] = {}
    for code, syns in currencies.items():
        for surface in (code, *syns):
            key = lexical_key(surface)
            if key in currency_index and currency_index[key] != code:
                raise OntologyError(f"currency synonym '{surface}' maps to two currencies")
            currency_index[key] = code

    default_currency = str(raw.get("default_currency", "EGP"))
    if currencies and default_currency not in currencies:
        raise OntologyError(f"default_currency '{default_currency}' is not listed under currencies")

    return Ontology(
        version=str(raw["version"]),
        default_currency=default_currency,
        intents=intents,
        slots=slots,
        ordinals=ordinals,
        currencies=currencies,
        synonym_index={name: _build_synonym_index(slot) for name, slot in slots.items()},
        currency_index=currency_index,
    )


@lru_cache(maxsize=1)
def get_default_ontology() -> Ontology:
    """Cached ontology from configs/ontology.yaml."""
    return load_ontology(DEFAULT_ONTOLOGY_PATH)
