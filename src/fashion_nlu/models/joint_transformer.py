"""E3 — joint intent classification + slot filling with a pretrained transformer encoder.

Architecture (in the style of JointBERT, Chen et al. 2019, arXiv 1902.10909):
  * encoder: a pretrained BERT-family model (DistilBERT / BERT-base, both Apache-2.0)
  * intent head: dropout + linear layer on the first ([CLS]) token
  * slot head:   dropout + linear layer on every sub-token; the BIO label is predicted on the FIRST
                 sub-token of each word of our own tokenizer (other sub-tokens are ignored, label -100)
  * loss: cross-entropy(intent) + slot_loss_weight * cross-entropy(slots)

Words come from `fashion_nlu.preprocessing.tokenize`, so predicted spans map back to exact character
offsets and are scored by the same metric as every other model. Values are filled by the shared
normaliser (`attach_values`).

Training: AdamW, linear warm-up (10%) then linear decay, mixed precision on CUDA, early stopping on
the validation selection score = mean(intent macro-F1, slot F1). The best epoch's weights are kept.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from fashion_nlu.data.bio import CharSpan, bio_to_spans, spans_to_bio
from fashion_nlu.models.base import NLUModel, PredSpan, Prediction, attach_values
from fashion_nlu.preprocessing.tokenize import tokenize
from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.ontology import get_default_ontology
from fashion_nlu.schema.records import UtteranceRecord

IGNORE = -100


@dataclass
class JointConfig:
    pretrained: str = "distilbert/distilbert-base-uncased"
    lr: float = 5e-5
    batch_size: int = 16
    max_epochs: int = 20
    patience: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    dropout: float = 0.1
    slot_loss_weight: float = 1.0
    max_length: int = 64
    seed: int = 0
    fp16: bool = True
    history: list[dict[str, float]] = field(default_factory=list)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class JointEncoder(nn.Module):
    def __init__(self, pretrained: str, n_intents: int, n_tags: int, dropout: float) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, n_intents)
        self.slot_head = nn.Linear(hidden, n_tags)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.dropout(h)
        return self.intent_head(h[:, 0]), self.slot_head(h)


class JointTransformerNLU(NLUModel):
    def __init__(self, name: str, config: Optional[JointConfig] = None, device: Optional[str] = None) -> None:
        self.name = name
        self.cfg = config or JointConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ont = get_default_ontology()
        self.intents = list(ont.intent_names)
        self.tags = ont.bio_labels()
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.normalizer = ValueNormalizer(ont)
        self.tokenizer = None
        self.model: Optional[JointEncoder] = None
        self.best_epoch: Optional[int] = None
        self.train_seconds: Optional[float] = None

    # ------------------------------------------------------------------ encoding
    def _encode(self, texts: Sequence[str], tags: Optional[Sequence[Sequence[str]]] = None):
        words = [[t.text for t in tokenize(x)] or ["."] for x in texts]
        enc = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=self.cfg.max_length,
                             padding=True, return_tensors="pt")
        first_idx = []  # per example: sub-token index of the first piece of each word
        labels = torch.full(enc["input_ids"].shape, IGNORE, dtype=torch.long)
        for b in range(len(words)):
            seen, firsts = set(), []
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and w not in seen:
                    seen.add(w)
                    firsts.append(pos)
                    if tags is not None:
                        labels[b, pos] = self.tag_index[tags[b][w]]
            first_idx.append(firsts)
        return enc, labels, first_idx

    # ------------------------------------------------------------------ training
    def fit(self, train: Sequence[UtteranceRecord], validation: Sequence[UtteranceRecord]) -> "JointTransformerNLU":
        from fashion_nlu.evaluation.metrics import intent_metrics, slot_metrics  # avoid import cycle

        cfg = self.cfg
        set_seed(cfg.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.pretrained)
        self.model = JointEncoder(cfg.pretrained, len(self.intents), len(self.tags), cfg.dropout).to(self.device)
        texts = [r.text for r in train]
        y_int = torch.tensor([self.intents.index(r.intent) for r in train])
        y_tags = [spans_to_bio(tokenize(r.text), [CharSpan(s.label, s.start, s.end) for s in r.spans]) for r in train]

        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        params = [
            {"params": [p for n, p in self.model.named_parameters() if not n.endswith(no_decay)], "weight_decay": cfg.weight_decay},
            {"params": [p for n, p in self.model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(params, lr=cfg.lr)
        steps_per_epoch = math.ceil(len(texts) / cfg.batch_size)
        total = steps_per_epoch * cfg.max_epochs
        warm = max(1, int(cfg.warmup_ratio * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        use_amp = cfg.fp16 and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        ce = nn.CrossEntropyLoss(ignore_index=IGNORE)
        rng = np.random.default_rng(cfg.seed)

        best_score, best_state, bad = -1.0, None, 0
        cfg.history = []
        t0 = time.perf_counter()
        for epoch in range(1, cfg.max_epochs + 1):
            self.model.train()
            order = rng.permutation(len(texts))
            losses = []
            for k in range(0, len(order), cfg.batch_size):
                idx = order[k:k + cfg.batch_size]
                enc, labels, _ = self._encode([texts[i] for i in idx], [y_tags[i] for i in idx])
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                    li, ls = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
                    loss = ce(li.float(), y_int[idx].to(self.device)) + cfg.slot_loss_weight * ce(
                        ls.float().reshape(-1, len(self.tags)), labels.to(self.device).reshape(-1))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
            preds = self.predict([r.text for r in validation])
            im = intent_metrics([r.intent for r in validation], [p.intent for p in preds], self.intents)
            sf = slot_metrics(validation, preds)["micro"]["f1"]
            score = (im["macro_f1"] + sf) / 2
            cfg.history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_intent_acc": im["accuracy"],
                                "val_intent_macro_f1": im["macro_f1"], "val_slot_f1": sf, "val_selection_score": score})
            if score > best_score + 1e-6:
                best_score, bad, self.best_epoch = score, 0, epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        self.train_seconds = time.perf_counter() - t0
        self.model.load_state_dict(best_state)
        return self

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        assert self.model is not None, "fit or load first"
        self.model.eval()
        out: list[Prediction] = []
        for k in range(0, len(texts), 64):
            chunk = list(texts[k:k + 64])
            enc, _, first_idx = self._encode(chunk)
            li, ls = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            probs = torch.softmax(li.float(), dim=-1).cpu().numpy()
            tag_ids = ls.argmax(-1).cpu().numpy()
            for b, text in enumerate(chunk):
                p = {lab: float(probs[b, i]) for i, lab in enumerate(self.intents)}
                intent = max(p, key=p.get)
                spans: list[PredSpan] = []
                toks = tokenize(text)
                if intent != "SMALL_TALK_HELP" and toks:
                    tags = [self.tags[tag_ids[b, pos]] for pos in first_idx[b]]
                    tags += ["O"] * (len(toks) - len(tags))  # words lost to truncation
                    spans = [PredSpan(s.start, s.end, s.label) for s in bio_to_spans(toks, tags)]
                    spans = attach_values(text, spans, self.normalizer)
                out.append(Prediction(intent, spans, p))
        return out

    def config(self) -> dict[str, Any]:
        d = asdict(self.cfg)
        d.update({"best_epoch": self.best_epoch, "train_seconds": self.train_seconds, "device": str(self.device),
                  "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
                  "n_parameters": sum(p.numel() for p in self.model.parameters()) if self.model else None})
        return d

    # ------------------------------------------------------------------ persistence (for the API stage)
    @classmethod
    def load(cls, directory: Path, device: Optional[str] = None) -> "JointTransformerNLU":
        import json

        directory = Path(directory)
        meta = json.loads((directory / "joint_config.json").read_text(encoding="utf-8"))
        obj = cls(meta["name"], JointConfig(**meta["config"]), device)
        if meta["intents"] != obj.intents or meta["tags"] != obj.tags:
            raise ValueError("saved model was trained with a different ontology")
        obj.tokenizer = AutoTokenizer.from_pretrained(directory)
        obj.model = JointEncoder(obj.cfg.pretrained, len(obj.intents), len(obj.tags), obj.cfg.dropout)
        obj.model.load_state_dict(torch.load(directory / "joint_model.pt", map_location="cpu"))
        obj.model.to(obj.device)
        return obj

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "joint_model.pt")
        self.tokenizer.save_pretrained(directory)
        cfg = asdict(self.cfg)
        cfg.pop("history")
        (directory / "joint_config.json").write_text(__import__("json").dumps(
            {"name": self.name, "config": cfg, "intents": self.intents, "tags": self.tags}, indent=2), encoding="utf-8")
