"""Response engine: fills templates and Bitext responses, trims and personalizes them.

Course topic: Chatbots — response generation for a task-oriented bot:
template filling (slot markers), retrieval-based responses with placeholder
substitution, length control and light personalization. Spec §7.13 ``engine.py``.

* :meth:`ResponseEngine.render` — one of our templates (:mod:`templates`);
  ``{marker}`` values come from the context (slots, backend results), then the
  company facts (``config/company_info.json``), then
  :data:`templates.MARKER_FALLBACKS`.
* :meth:`ResponseEngine.fill_placeholders` — Bitext ``{{Placeholder}}``:
  (1) slot echo (``slot_data.PLACEHOLDER_TO_SLOT`` + the known slots),
  (2) company facts (``placeholder_values``), (3) ``generic_placeholder_fallbacks``,
  (4) a naming rule for the ~300 other placeholders (:func:`placeholder_default`):
  pages / URLs -> the account page, e-mail / phone / hours -> the support facts,
  "... Number" / "... Status" -> "your ...", anything else is a UI label and
  stays as written ("Forgot PIN"). Then **no "{{" may be left** (asserted).
* :meth:`ResponseEngine.trim` — at most ``response.max_sentences`` sentences;
  numbered / bulleted lines count as one sentence each and are never cut, and
  a list that is already started is finished.
* :meth:`ResponseEngine.personalize` — the customer's first name, at most once
  every 3 bot turns (the caller passes the turn counters).
* :meth:`ResponseEngine.respond` — retrieval (:mod:`retriever`) + all of the
  above; None when the intent has no Bitext responses. On the GPU profile the
  retriever compares messages with the fine-tuned bi-encoder (P-G3) instead of
  TF-IDF (``response.gpu_use_biencoder``).
* GPU profile (P-G4): for INFO intents (``gpu.generator.use_for_types``) the
  fine-tuned FLAN-T5 generator (:mod:`generator`) writes the reply, which is
  used only if all guardrails (:mod:`guardrails`) pass; otherwise the
  retrieved response. The generator is lazy-loaded on the first INFO reply.
  Guardrail 5 needs the intent classifier: :meth:`set_intent_classifier`
  (without one the generator is not used at all, since every reply would be
  rejected). ``last_source`` says which one answered ("generator" / "retrieval").
"""

from __future__ import annotations

import logging
import random
import re
from typing import Any, Mapping

from chatbot.response import templates as T

logger = logging.getLogger(__name__)

PLACEHOLDER_RE = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
LIST_LINE_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
PERSONALIZE_EVERY = 3
_KEEP_CASE_FIRST = ("I", "I'm", "I've", "I'll", "I'd")
_GREETING_START = re.compile(r"^(Hi|Hello|Hey)\b[,!]?\s*", re.IGNORECASE)


def _join_list(items: list[str]) -> str:
    items = [str(i) for i in items if str(i)]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def company_facts(company: Mapping[str, Any]) -> dict[str, str]:
    """Template markers filled from ``company_info.json``."""
    pol = company.get("policies", {})
    sup = company.get("support", {})
    return {
        "bot_name": company.get("bot_name", "Nova"), "company_name": company.get("company_name", "NovaTech"),
        "support_hours": sup.get("hours", {}).get("display", ""), "support_phone": sup.get("phone", ""),
        "support_email": sup.get("email", ""), "ticket_response_time": sup.get("ticket_response_time", ""),
        "refund_processing": pol.get("refund_processing", ""), "refund_window_days": str(pol.get("refund_window_days", "")),
        "currency": pol.get("currency", "EGP"), "orders_page": company.get("orders_page_url", ""),
        "account_page": company.get("account_page_url", ""), "warranty_months": str(pol.get("warranty_months", "")),
        "payment_methods": _join_list(pol.get("payment_methods", [])),
        "reset_link_hours": str(pol.get("password_reset_link_valid_hours", "")),
    }


def placeholder_default(name: str, company: Mapping[str, Any]) -> str:
    """Fallback text for a Bitext placeholder that no slot, fact or generic fallback covers."""
    low = name.lower()
    sup = company.get("support", {})
    if "url" in low or "page" in low:
        return str(company.get("account_page_url") or company.get("website_url") or "our website")
    if "email" in low:
        return str(sup.get("email", "our support email"))
    if "phone" in low or "toll-free" in low or "number" in low and ("support" in low or "contact" in low):
        return str(sup.get("phone", "our support line"))
    if "hours" in low:
        return str(sup.get("hours", {}).get("display", "our working hours"))
    if "team" in low or low in ("company", "company name"):
        return str(company.get("company_name", "NovaTech")) + (" support team" if "team" in low else "")
    if re.search(r"\b(number|status|tracking|history|time|date|amount|id|code)\b", low):
        return f"your {low}"
    return name.strip()


class ResponseEngine:
    """Template rendering + Bitext response filling (see module docstring)."""

    def __init__(self, cfg: dict[str, Any] | None = None, retriever: Any = "auto",
                 company: Mapping[str, Any] | None = None, seed: int | None = None,
                 generator: Any = "auto", intent_classifier: Any = None) -> None:
        if cfg is None:
            from chatbot.config import load_config

            cfg = load_config()
        self.cfg = cfg
        rc = cfg.get("response", {})
        self.max_sentences = int(rc.get("max_sentences", 6))
        self.rng = random.Random(seed if seed is not None else int(cfg.get("seed", 42))) \
            if rc.get("randomize_templates", True) else None
        if company is None:
            from chatbot.config import load_company_info

            company = load_company_info()
        self.company = company
        self.facts = company_facts(company)
        self._retriever = retriever
        self._generator = generator
        self.intent_classifier = intent_classifier
        self.last_source = ""

    @property
    def retriever(self) -> Any:
        """The response retriever (loaded once), or None when it is missing (R6: templates only)."""
        if self._retriever == "auto":
            from chatbot.response.retriever import ResponseRetriever

            try:
                self._retriever = ResponseRetriever.load(cfg=self.cfg)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Response retriever unavailable (%s): template replies only", exc)
                self._retriever = None
            if self._retriever is not None and self.cfg.get("response", {}).get("gpu_use_biencoder", True):
                self._attach_biencoder(self._retriever)
        return self._retriever

    def _attach_biencoder(self, retriever: Any) -> None:
        """GPU profile: similarity by the fine-tuned bi-encoder instead of TF-IDF (spec §7.13 / §18.7)."""
        from chatbot.config import get_path
        from chatbot.qa.biencoder import gpu_biencoder
        from chatbot.response.retriever import BIENCODER_CACHE

        bi = gpu_biencoder(self.cfg, "response.gpu_use_biencoder")
        if bi is None:
            return
        try:
            retriever.attach_encoder(bi, get_path("models", self.cfg) / BIENCODER_CACHE)
            logger.info("Response retriever uses the fine-tuned bi-encoder")
        except Exception as exc:  # noqa: BLE001 - keep TF-IDF (R6)
            logger.warning("Bi-encoder response retrieval unavailable (%s); TF-IDF", exc)
            retriever.encoder, retriever.embeddings = None, None

    # --- generator (GPU profile, P-G4) ---------------------------------------------------------------
    def set_intent_classifier(self, classify: Any) -> None:
        """``classify(text) -> intent`` for guardrail 5 (e.g. :meth:`chatbot.nlu.pipeline.NLU.classify`)."""
        self.intent_classifier = classify
        if self._generator not in (None, "auto"):
            self._generator.guardrails.classify = classify

    def _generator_wanted(self) -> bool:
        from chatbot import hw
        from chatbot.response.generator import hyper_parameters, is_trained

        if self.cfg.get("hardware", {}).get("profile") != "gpu" or not hyper_parameters(self.cfg).get("enabled", True):
            return False
        if not is_trained(self.cfg):
            logger.warning("Generator not trained (train_all.py --profile gpu --only generator): retrieval only")
            return False
        return hw.cuda_available()

    def generator_for(self, intent: str) -> Any:
        """The :class:`GuardedGenerator` when ``intent`` may use it, else None (built on first use)."""
        if self._generator is None:
            return None
        if self.intent_classifier is None:      # guardrail 5 would reject every reply: do not generate
            return None
        if self._generator == "auto":
            from chatbot.response.generator import intent_types

            types = intent_types(self.cfg)
            use = {str(t).upper() for t in self.cfg.get("gpu", {}).get("generator", {}).get("use_for_types", ["INFO"])}
            if types.get(intent, "").upper() not in use:
                return None
            self._generator = self._build_generator(types) if self._generator_wanted() else None
            if self._generator is None:
                return None
        return self._generator if self._generator.applies(intent) else None

    def _build_generator(self, types: Mapping[str, str] | None = None) -> Any:
        from chatbot.qa.biencoder import gpu_biencoder
        from chatbot.response.generator import GuardedGenerator, ResponseGenerator
        from chatbot.response.guardrails import Guardrails

        gen = ResponseGenerator(self.cfg)
        if not gen.load():
            return None
        r = self.retriever
        encoder = getattr(r, "encoder", None) if r is not None else None
        encoder = encoder or gpu_biencoder(self.cfg, "gpu.generator guardrail 3")
        guards = Guardrails(self.cfg, engine=self, encoder=encoder, classify=self.intent_classifier,
                            training_placeholders=gen.training_placeholders)
        logger.info("Guarded response generator ready (encoder: %s)", getattr(encoder, "name", None))
        return GuardedGenerator(gen, guards, self.cfg, types)

    # --- templates ---------------------------------------------------------------------------------
    def fill_markers(self, template: str, ctx: Mapping[str, Any]) -> str:
        def value(m: re.Match[str]) -> str:
            key = m.group(1)
            v = ctx.get(key)
            if v is None or v == "":
                v = self.facts.get(key) or T.MARKER_FALLBACKS.get(key, "")
            return str(v)

        out = T.MARKER_RE.sub(value, template)
        return re.sub(r"\s+([.,!?])", r"\1", re.sub(r"[ \t]{2,}", " ", out)).strip()

    def render(self, kind: str, **ctx: Any) -> str:
        """A filled template of ``kind`` (``fallback`` for an unknown kind, with a WARNING)."""
        if kind not in T.TEMPLATES:
            logger.warning("Unknown template kind %r; using fallback", kind)
            kind = "fallback"
        out = self.fill_markers(T.choose(kind, self.rng), ctx)
        assert "{" not in out, f"unfilled marker in {kind!r}: {out}"
        return out

    # --- Bitext responses ----------------------------------------------------------------------------
    def fill_placeholders(self, text: str, slots: Mapping[str, Any] | None = None) -> str:
        """Replace every ``{{Placeholder}}`` (see module docstring); asserts that none is left."""
        from chatbot.nlu.slot_data import PLACEHOLDER_TO_SLOT

        slots = slots or {}
        values = self.company.get("placeholder_values", {})
        generic = {k: v for k, v in self.company.get("generic_placeholder_fallbacks", {}).items() if k != "_default"}

        def value(m: re.Match[str]) -> str:
            name = m.group(1).strip()
            slot = PLACEHOLDER_TO_SLOT.get(name)
            if slot == "customer_name" and slots.get("customer_name"):
                full = str(slots["customer_name"]).split()
                if name == "Client First Name":
                    return full[0]
                if name == "Client Last Name":
                    return " ".join(full[1:])
                return " ".join(full)
            if slot and slot != "customer_name" and slots.get(slot) and name != "Currency Symbol":
                return str(slots[slot])
            if name in values:
                return str(values[name])
            if name in generic:
                return str(generic[name])
            return placeholder_default(name, self.company)

        out = PLACEHOLDER_RE.sub(value, text)
        out = re.sub(r"[ \t]{2,}", " ", out)
        out = re.sub(r"\s+([.,!?;:])", r"\1", out)
        assert "{{" not in out, f"unfilled placeholder: {out[:120]}"
        return out.strip()

    def trim(self, text: str, max_sentences: int | None = None) -> str:
        """At most ``max_sentences`` sentences; list lines are kept whole and a started list is finished."""
        from chatbot.qa.kb_docs import split_sentences

        limit = int(max_sentences or self.max_sentences)
        out: list[str] = []
        count = 0
        in_list = False
        for line in text.splitlines():
            if not line.strip():
                if count < limit and out:
                    out.append("")
                in_list = False
                continue
            if LIST_LINE_RE.match(line):
                if count >= limit and not in_list:
                    break
                out.append(line.rstrip())
                count += 1
                in_list = True
                continue
            if count >= limit:
                break
            in_list = False
            keep = []
            for sent in split_sentences(line.strip()):
                if count >= limit:
                    break
                keep.append(sent)
                count += 1
            out.append(" ".join(keep))
        return "\n".join(out).strip()

    @staticmethod
    def should_personalize(bot_turn: int, last_personalized_turn: int | None) -> bool:
        return last_personalized_turn is None or bot_turn - last_personalized_turn >= PERSONALIZE_EVERY

    def personalize(self, text: str, first_name: str | None, bot_turn: int = 0,
                    last_personalized_turn: int | None = None) -> tuple[str, bool]:
        """Add the first name ("Hi Sara, ..." / "Sara, ...") when allowed; returns (text, used)."""
        if not first_name or not text or not self.should_personalize(bot_turn, last_personalized_turn):
            return text, False
        if first_name.lower() in text.lower():
            return text, False
        m = _GREETING_START.match(text)
        if m:
            return f"{m.group(1)} {first_name}, {text[m.end():]}", True
        first = text.split()[0]
        rest = text
        proper = first.startswith((self.facts["company_name"], self.facts["bot_name"]))
        if first not in _KEEP_CASE_FIRST and not (first[:2].isupper() or proper):
            rest = text[0].lower() + text[1:]
        return f"{first_name}, {rest}", True

    def respond(self, intent: str, user_text: str, slots: Mapping[str, Any] | None = None,
                first_name: str | None = None, bot_turn: int = 0,
                last_personalized_turn: int | None = None) -> tuple[str, bool] | None:
        """Retrieved + filled + trimmed + personalized Bitext response, or None (no response for this intent)."""
        r = self.retriever
        if r is None or not r.has_intent(intent):
            return None
        raw = r.best_response(intent, user_text)
        if raw is None:
            return None
        self.last_source = "retrieval"
        try:
            gen = self.generator_for(intent)
            if gen is not None:
                from chatbot.hw import with_cpu_fallback

                out = with_cpu_fallback(gen.respond, intent, user_text, slots, raw)
                if out.used and out.text:
                    raw, self.last_source = out.text, "generator"
        except Exception as exc:  # noqa: BLE001 - the retrieved response is always there (R6)
            logger.warning("Generator failed (%s); retrieved response used", exc)
        try:
            text = self.trim(self.fill_placeholders(raw, slots))
        except AssertionError as exc:
            logger.error("Response filling failed (%s); template reply instead", exc)
            return None
        return self.personalize(text, first_name, bot_turn, last_personalized_turn)
