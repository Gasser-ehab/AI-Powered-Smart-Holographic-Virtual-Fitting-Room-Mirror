"""Typed data records shared by the dataset, the models, the dialogue manager and the API.

Two layers are kept separate on purpose:
  * span annotations (character offsets into the original text)  -> entity-level P/R/F1
  * canonical values (`Span.value`, from the ontology lexicon)    -> what the backend consumes

Label *names* (intents, slots) are plain strings here and are checked against the ontology by
`fashion_nlu.data.validate`, so that the ontology YAML stays the only place labels are defined.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1.1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- provenance

class DataSource(str, Enum):
    """Where an example came from. Reported separately in every result table."""

    SCHEMA_EXAMPLE = "schema_example"          # illustrative examples from the proposal/brief; not training data
    TEAM_WRITTEN = "team_written"              # written by a team member
    TEMPLATE_GENERATED = "template_generated"  # produced from a team-written template + lexicon
    LLM_PARAPHRASE = "llm_paraphrase"          # paraphrased by an LLM, then checked by a team member
    SIMMC2_REANNOTATED = "simmc2_reannotated"  # SIMMC 2.0 user turn re-annotated into our schema
    USER_STUDY = "user_study"                  # collected from consenting participants
    EXTERNAL_SYNTHETIC = "external_synthetic"  # supplied ready-made; written to mimic users or of unconfirmed authorship


VariationTag = Literal[
    "short_command", "polite", "question", "paraphrase", "misspelling", "price_expression",
    "ambiguous", "multi_intent", "negation", "colloquial", "follow_up", "asr_style",
]

ContextPhenomenon = Literal[
    "positional_reference",   # "the second one"
    "deictic_reference",      # "it", "this one", "these jeans"
    "anaphoric_other",        # "the other one"
    "attribute_reference",    # "try the red one" (item picked by description among results)
    "relative_price",         # "something cheaper"
    "relative_attribute",     # "a size up", "darker"
    "ellipsis",               # "and in white?"
    "preference_carryover",   # earlier "I hate yellow" must still constrain search
]


# --------------------------------------------------------------------------- annotation layer

class Span(_Strict):
    """A labelled character span in the original utterance text (end is exclusive)."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    label: str
    text: str = Field(min_length=1, description="Must equal utterance_text[start:end]")
    value: Any = Field(default=None, description="Canonical value from the ontology (see validator)")
    role: Optional[Literal["base", "target"]] = Field(
        default=None, description="Outfit/compare role of a CATEGORY span, e.g. 'what goes with these jeans' -> base"
    )

    @model_validator(mode="after")
    def _check_order(self) -> "Span":
        if self.end <= self.start:
            raise ValueError(f"span end ({self.end}) must be greater than start ({self.start})")
        return self


class ContextInfo(_Strict):
    requires_context: bool = False
    phenomena: list[ContextPhenomenon] = Field(default_factory=list)


class ActionType(str, Enum):
    SEARCH = "SEARCH"
    FILTER = "FILTER"
    TRY_ON = "TRY_ON"
    MODIFY = "MODIFY"
    RECOMMEND = "RECOMMEND"
    COMPARE = "COMPARE"
    SELECT = "SELECT"
    RESPOND = "RESPOND"
    CLARIFY = "CLARIFY"


# Default mapping from an intent to the action it produces when nothing is ambiguous.
INTENT_TO_ACTION: dict[str, ActionType] = {
    "SEARCH_CLOTHING": ActionType.SEARCH,
    "FILTER_PRICE": ActionType.FILTER,
    "TRY_ON_ITEM": ActionType.TRY_ON,
    "CHANGE_ATTRIBUTE": ActionType.MODIFY,
    "RECOMMEND_OUTFIT": ActionType.RECOMMEND,
    "COMPARE_ITEMS": ActionType.COMPARE,
    "SELECT_ITEM": ActionType.SELECT,
    "SMALL_TALK_HELP": ActionType.RESPOND,
}


class ItemRef(_Strict):
    """Symbolic reference to a garment, resolved to catalogue IDs by the dialogue manager."""

    kind: Literal["position", "deictic", "category", "item_id"]
    value: Union[int, str]
    scope: Literal["last_results", "active_item", "history"] = "last_results"


class ActionFrame(_Strict):
    """Expected structured action for an utterance (symbolic, catalogue-independent)."""

    type: ActionType
    constraints: dict[str, Any] = Field(
        default_factory=dict, description="Canonical constraints, e.g. {'category': 't-shirt', 'color': 'black'}"
    )
    targets: list[ItemRef] = Field(default_factory=list)
    clarification_question: Optional[str] = None


class RecordMeta(_Strict):
    source: DataSource
    author: Optional[str] = Field(default=None, description="Annotator/author code, e.g. 'A1' (no personal names)")
    paraphrase_group: Optional[str] = Field(
        default=None, description="Examples sharing a meaning/template; a group never spans two splits"
    )
    template_id: Optional[str] = None
    variation_tags: list[VariationTag] = Field(default_factory=list)
    ambiguous: bool = False
    multi_intent: bool = False
    guideline_version: str = SCHEMA_VERSION
    notes: str = ""


class UtteranceRecord(_Strict):
    """One annotated user utterance (one JSONL line)."""

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    text: str = Field(min_length=1)
    intent: str
    spans: list[Span] = Field(default_factory=list)
    dialogue_id: Optional[str] = None
    turn_index: Optional[int] = Field(default=None, ge=0)
    context: ContextInfo = Field(default_factory=ContextInfo)
    expected_action: Optional[ActionFrame] = None
    meta: RecordMeta

    @model_validator(mode="after")
    def _check_dialogue_fields(self) -> "UtteranceRecord":
        if (self.dialogue_id is None) != (self.turn_index is None):
            raise ValueError("dialogue_id and turn_index must be given together")
        return self


# --------------------------------------------------------------------------- API output layer

class IntentScore(_Strict):
    intent: str
    probability: float = Field(ge=0.0, le=1.0)


class SlotPrediction(_Strict):
    label: str
    text: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    value: Any = None
    role: Optional[Literal["base", "target"]] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


ClarificationReason = Literal["low_confidence", "missing_slot", "unresolved_reference", "ambiguous", "multi_intent"]


class NLUResult(_Strict):
    """Response body of POST /nlp/understand (stateless NLU)."""

    text: str
    normalized_text: str
    intent: str
    confidence: float = Field(ge=0.0, le=1.0)
    intent_top_k: list[IntentScore] = Field(default_factory=list)
    slots: list[SlotPrediction] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_reason: Optional[ClarificationReason] = None
    model_name: str
    ontology_version: str
    schema_version: str = SCHEMA_VERSION

    def slot_values(self) -> dict[str, Any]:
        """Compact {slot: value} view (lower-case keys); repeated slots become lists."""
        out: dict[str, Any] = {}
        for slot in self.slots:
            key = slot.label.lower()
            value = slot.value if slot.value is not None else slot.text
            if key in out:
                out[key] = out[key] if isinstance(out[key], list) else [out[key]]
                out[key].append(value)
            else:
                out[key] = value
        return out
