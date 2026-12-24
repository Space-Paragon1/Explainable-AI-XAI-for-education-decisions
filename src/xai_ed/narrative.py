"""
narrative.py — An explanation in plain sentences that says nothing the model did not.

``Facts`` holds everything a text may use: which factors raise or lower the estimate, the
actions the advice suggests and the support on offer. ``template`` turns them into sentences
in English, Spanish or French. A text from anywhere else (a language model, a colleague's
script) can be plugged in with ``XAI_ED_NARRATIVE_WRITER``; it has to say per sentence which
factor it is about and in which direction, and ``problems`` compares that, and the words
themselves, with the facts. One problem is enough for the template to be used instead.

Nothing here contacts anything: the writer, if there is one, is the institution's own choice,
and it is given the facts of one student without their ID.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import import_module
from typing import Any, Literal

import numpy as np

from .config import FEATURE_COLUMNS, STRUCTURAL_FEATURES
from .translator import describe_value

logger = logging.getLogger("xai_ed.narrative")

Audience = Literal["student", "advisor"]
Direction = Literal["helps", "lowers", "action"]
Writer = Callable[[dict[str, Any]], Sequence[Mapping[str, Any]]]
MAX_ACTIONS = 3
MAX_WORDS = 160
MAX_GRADE = 9.0  # Flesch–Kincaid grade of a text for students

# How each factor is named, and words that give it away in a text
NAMES: dict[str, dict[str, str]] = {
    "en": {
        "study_time_min": "study time",
        "practice_completion_rate": "practice work",
        "avg_quiz_score": "quiz results",
        "quiz_attempts": "practice quizzes",
        "hint_usage_rate": "use of hints",
        "attendance_rate": "attendance",
        "days_since_last_activity": "recent activity",
        "stress_index": "stress",
        "prereq_mastery": "grasp of the earlier topics",
        "device_reliability": "device",
    },
    "es": {
        "study_time_min": "tiempo de estudio",
        "practice_completion_rate": "trabajo de práctica",
        "avg_quiz_score": "resultados en los cuestionarios",
        "quiz_attempts": "cuestionarios de práctica",
        "hint_usage_rate": "uso de pistas",
        "attendance_rate": "asistencia",
        "days_since_last_activity": "actividad reciente",
        "stress_index": "estrés",
        "prereq_mastery": "dominio de los temas previos",
        "device_reliability": "dispositivo",
    },
    "fr": {
        "study_time_min": "temps d'étude",
        "practice_completion_rate": "travail d'entraînement",
        "avg_quiz_score": "résultats aux quiz",
        "quiz_attempts": "quiz d'entraînement",
        "hint_usage_rate": "recours aux indices",
        "attendance_rate": "assiduité",
        "days_since_last_activity": "activité récente",
        "stress_index": "stress",
        "prereq_mastery": "maîtrise des notions préalables",
        "device_reliability": "appareil",
    },
}
LANGUAGES = {"en": "English", "es": "Español", "fr": "Français"}
CUES: dict[str, str] = {
    "study_time_min": r"stud(y|ied|ying)( \w+)? (time|hours?|minutes?|sessions?)|time (you )?(put|spen\w+)|tiempo de estudio|temps d.étude",
    "practice_completion_rate": r"practice (work|problems?|completion|tasks?|exercises?)|homework|trabajo de práctica|ejercicios|travail d.entraînement|exercices",
    "avg_quiz_score": r"quiz (results?|scores?|marks?|grades?)|test scores?|resultados en los cuestionarios|résultats aux quiz",
    "quiz_attempts": r"practice quiz\w*|quiz attempts?|more quizzes|cuestionarios de práctica|quiz d.entraînement",
    "hint_usage_rate": r"\bhints?\b|\bpistas?\b|\bindices\b",
    "attendance_rate": r"attend\w*|(to|in|miss\w*|skip\w*) class|class(es| sessions?)|asistencia|assiduité|présence",
    "days_since_last_activity": r"recent activity|active|activity|log(ging)? ?in|inactiv\w+|actividad reciente|activité récente",
    "stress_index": r"stress\w*|anxi\w+|estrés|anxi\w+",
    "prereq_mastery": r"earlier topics|prerequisite\w*|foundations?|temas previos|notions préalables",
    "device_reliability": r"\bdevices?\b|laptop|computer|internet|dispositivo|ordenador|appareil|ordinateur",
}
GOOD = r"higher|help(s|ed|ing)? you|working (well )?for you|strengths?|raises?|good|great|strong|going well|punto fuerte|a tu favor|sube|point fort|en votre faveur|augmente"
BAD = r"lowers?|holds? you back|holding|hurts?|weak\w*|poor\w*|bad\w*|too (little|low|few)|drags?|baja|perjudica|débil|baisse|pénalise|faible"
# Never in a text for a student: labels, verdicts and the raw score
FORBIDDEN = r"at[- ]risk|risk score|fail(s|ed|ing|ure)?\b|lazy|probabilit\w+|predict\w*|en riesgo|fracas\w+|suspen\w+|probabilidad|à risque|échec|échou\w+|probabilité"

T: dict[str, dict[str, str]] = {
    "en": {
        "open_flag": "You are building toward mastery, and some extra support now can help.",
        "open_ok": "You are on track. Keep going!",
        "helps": "Your {x} is a strength.",
        "helps_plural": "Your {x} are a strength.",
        "action_up": "Aim to raise {your} {x} from {a} to {b}.",
        "action_down": "Aim to lower {your} {x} from {a} to {b}.",
        "one_step": "One good next step is to focus on {your} {x}.",
        "support": "Your school can help too: ask about {x}.",
        "close": "This is an estimate, not a judgement about you. If it does not fit your situation, please say so.",
        "adv_open": "P(mastery) {p}, threshold {t}: {verdict}.",
        "adv_flag": "flagged for support",
        "adv_ok": "not flagged",
        "adv_helps": "The estimate is higher because of their {x}.",
        "adv_lowers": "The estimate is lower because of their {x}.",
        "adv_unsure": "The estimate is lower because of their {x}, but refitted models disagree on this.",
        "adv_action": "Within reach: {x} from {a} to {b}.",
        "adv_support": "The institution can offer: {x}.",
        "and": " and ",
    },
    "es": {
        "open_flag": "Vas camino de dominar la materia, y un poco de apoyo ahora puede ayudarte.",
        "open_ok": "Vas por buen camino. ¡Sigue así!",
        "helps": "Tu {x} es un punto fuerte.",
        "helps_plural": "Tus {x} son un punto fuerte.",
        "action_up": "Intenta aumentar {your} {x} de {a} a {b}.",
        "action_down": "Intenta reducir {your} {x} de {a} a {b}.",
        "one_step": "Un buen siguiente paso es centrarte en {your} {x}.",
        "support": "Tu centro también puede ayudar: pregunta por {x}.",
        "close": "Esto es una estimación, no un juicio sobre ti. Si no refleja tu situación, dilo, por favor.",
        "adv_open": "P(dominio) {p}, umbral {t}: {verdict}.",
        "adv_flag": "señalado para recibir apoyo",
        "adv_ok": "no señalado",
        "adv_helps": "La estimación sube por: {x}.",
        "adv_lowers": "La estimación baja por: {x}.",
        "adv_unsure": "La estimación baja por: {x}, aunque los modelos reajustados no coinciden en ello.",
        "adv_action": "A su alcance: {x} de {a} a {b}.",
        "adv_support": "La institución puede ofrecer: {x}.",
        "and": " y ",
    },
    "fr": {
        "open_flag": "Vous progressez vers la maîtrise, et un peu de soutien maintenant peut aider.",
        "open_ok": "Vous êtes sur la bonne voie. Continuez !",
        "helps": "Votre {x} est un point fort.",
        "helps_plural": "Vos {x} sont un point fort.",
        "action_up": "Essayez d'augmenter {your} {x} de {a} à {b}.",
        "action_down": "Essayez de réduire {your} {x} de {a} à {b}.",
        "one_step": "Une bonne prochaine étape : vous concentrer sur {your} {x}.",
        "support": "Votre établissement peut aussi aider : renseignez-vous sur {x}.",
        "close": "C'est une estimation, pas un jugement sur vous. Si elle ne reflète pas votre situation, dites-le.",
        "adv_open": "P(maîtrise) {p}, seuil {t} : {verdict}.",
        "adv_flag": "signalé pour un soutien",
        "adv_ok": "non signalé",
        "adv_helps": "L'estimation augmente en raison de : {x}.",
        "adv_lowers": "L'estimation baisse en raison de : {x}.",
        "adv_unsure": "L'estimation baisse en raison de : {x}, mais les modèles réajustés ne s'accordent pas là-dessus.",
        "adv_action": "À portée : {x} de {a} à {b}.",
        "adv_support": "L'établissement peut proposer : {x}.",
        "and": " et ",
    },
}  # fmt: skip
PLURAL = {"avg_quiz_score", "quiz_attempts"}
YOUR = {"en": ("your", "your"), "es": ("tu", "tus"), "fr": ("votre", "vos")}  # one, several
MINUTES = {"en": "minutes a week", "es": "minutos por semana", "fr": "minutes par semaine"}
SUPPORT: dict[str, dict[str, str]] = {
    "en": {
        "device_loan": "a loan laptop",
        "tutoring": "tutoring on the earlier topics",
        "flexible_schedule": "flexible deadlines",
    },
    "es": {
        "device_loan": "un portátil en préstamo",
        "tutoring": "tutorías sobre los temas previos",
        "flexible_schedule": "plazos flexibles",
    },
    "fr": {
        "device_loan": "le prêt d'un ordinateur",
        "tutoring": "un tutorat sur les notions préalables",
        "flexible_schedule": "des délais flexibles",
    },
}


@dataclass(frozen=True)
class Facts:
    """All a text about one student may say. No ID, no group, nothing else to leak."""

    flagged: bool
    helps: tuple[str, ...]  # what raises the estimate, strongest first
    lowers: tuple[str, ...]
    unsure: tuple[str, ...] = ()  # of ``lowers``: refitted models disagree on the direction
    actions: tuple[tuple[str, float, float], ...] = ()  # feature, from, to
    support: tuple[str, ...] = ()
    probability: float | None = None  # for advisors only
    threshold: float | None = None


@dataclass(frozen=True)
class Narrative:
    """The sentences, where they came from, and what was wrong with a rejected text."""

    sentences: tuple[str, ...]
    source: Literal["template", "writer"]
    rejected_for: tuple[str, ...] = field(default=())
    about: tuple[tuple[str | None, Direction | None], ...] = ()  # per sentence: factor, direction

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def gather(
    values: Mapping[str, Any],
    shap: Sequence[float] | np.ndarray,
    flagged: bool,
    audience: Audience,
    advice: Mapping[str, Any] | None = None,
    margin: Sequence[float] | np.ndarray | None = None,
    probability: float | None = None,
    threshold: float | None = None,
    top_k: int = 3,
) -> Facts:
    """
    The facts for one student. Students hear nothing about circumstances they did not choose,
    nor any number for how likely they are to succeed. A value that was not recorded is not
    praised, nor is one the plan asks them to change. ``advice`` is an entry of the advice stage
    (``XaiService.student_advice``).
    """
    order = np.argsort(-np.abs(np.asarray(shap, dtype=float)))
    allowed = [
        FEATURE_COLUMNS[i]
        for i in order
        if audience == "advisor" or FEATURE_COLUMNS[i] not in STRUCTURAL_FEATURES
    ]
    phi = dict(zip(FEATURE_COLUMNS, np.asarray(shap, dtype=float), strict=True))
    spread = dict(zip(FEATURE_COLUMNS, margin, strict=True)) if margin is not None else {}

    def recorded(f: str) -> bool:
        return values.get(f) is not None and not np.isnan(float(values[f]))

    options = (advice or {}).get("options") or []
    actions = [
        (f, float(c["from"]), float(c["to"]))
        for f, c in (options[0]["changes"].items() if options and flagged else ())
    ]
    # A student is not told that something is a strength and, a line later, to change it
    asked = {f for f, _, _ in actions} if audience == "student" else set()
    helps = [f for f in allowed if phi[f] > 0 and recorded(f) and f not in asked][:top_k]
    lowers = [f for f in allowed if phi[f] < 0][:top_k]
    return Facts(
        flagged=flagged,
        helps=tuple(helps),
        lowers=tuple(lowers),
        unsure=tuple(f for f in lowers if abs(phi[f]) <= spread.get(f, 0)),
        actions=tuple(actions[:MAX_ACTIONS]),
        support=tuple((advice or {}).get("support") or ()) if flagged else (),
        probability=probability if audience == "advisor" else None,
        threshold=threshold if audience == "advisor" else None,
    )


def _from_to(feature: str, a: float, b: float, language: str) -> tuple[str, str]:
    """Both ends of a change as the language writes them, with the unit said once."""
    if feature == "study_time_min":
        return f"{a:.0f}", f"{b:.0f} {MINUTES[language]}"
    if feature == "quiz_attempts":
        return f"{a:.0f}", f"{b:.0f}"
    percent = "\u00a0%" if language == "fr" else "%"  # French keeps a space before the sign
    return (
        describe_value(feature, a).replace("%", percent),
        describe_value(feature, b).replace("%", percent),
    )


def _aim(feature: str, a: float, b: float, language: str, up: bool) -> str:
    """A step as a student reads it: to raise (``up``) or lower something from a to b."""
    start, goal = _from_to(feature, a, b, language)
    return T[language]["action_up" if up else "action_down"].format(
        your=YOUR[language][feature in PLURAL], x=NAMES[language][feature], a=start, b=goal
    )


def _claim(text: str, feature: str | None = None, direction: Direction | None = None) -> dict:
    return {"text": text, "feature": feature, "direction": direction}


def template(facts: Facts, audience: Audience, language: str = "en") -> list[dict[str, Any]]:
    """The facts in fixed sentences, each with the factor and direction it is about."""
    t, names = T[language], NAMES[language]
    support = [SUPPORT[language][s] for s in facts.support]
    joined = t["and"].join([", ".join(support[:-1]), support[-1]] if len(support) > 1 else support)
    out: list[dict[str, Any]] = []
    if audience == "advisor":
        assert facts.probability is not None and facts.threshold is not None
        out.append(
            _claim(
                t["adv_open"].format(
                    p=f"{facts.probability:.2f}",
                    t=f"{facts.threshold:.2f}",
                    verdict=t["adv_flag" if facts.flagged else "adv_ok"],
                )
            )
        )
        for f in facts.lowers:
            key = "adv_unsure" if f in facts.unsure else "adv_lowers"
            out.append(_claim(t[key].format(x=names[f]), f, "lowers"))
        for f in facts.helps:
            out.append(_claim(t["adv_helps"].format(x=names[f]), f, "helps"))
        for f, a, b in facts.actions:
            start, goal = _from_to(f, a, b, language)
            out.append(_claim(t["adv_action"].format(x=names[f], a=start, b=goal), f, "action"))
        if support:
            out.append(_claim(t["adv_support"].format(x=joined)))
        return out
    out.append(_claim(t["open_flag" if facts.flagged else "open_ok"]))
    for f in facts.helps[:2]:
        key = "helps_plural" if f in PLURAL else "helps"
        out.append(_claim(t[key].format(x=names[f]), f, "helps"))
    for f, a, b in facts.actions:
        out.append(_claim(_aim(f, a, b, language, up=b > a), f, "action"))
    if not facts.actions and facts.lowers:
        f = facts.lowers[0]
        text = t["one_step"].format(your=YOUR[language][f in PLURAL], x=names[f])
        out.append(_claim(text, f, "action"))
    if support:
        out.append(_claim(t["support"].format(x=joined)))
    out.append(_claim(t["close"]))
    return out


# ── The checks ────────────────────────────────────────────────────────────────


def _numbers(text: str) -> set[str]:
    return {
        n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", text)
    }


def _allowed_numbers(facts: Facts, feature: str | None) -> set[str]:
    allowed: set[str] = set()
    for f, a, b in facts.actions:
        if f == feature:
            allowed |= _numbers(describe_value(f, a)) | _numbers(describe_value(f, b))
    for p in (facts.probability, facts.threshold):
        if p is not None and feature is None:
            allowed |= _numbers(f"{p:.2f}") | _numbers(f"{p:.0%}")
    return allowed


def named(text: str) -> set[str]:
    """The factors a text mentions, by the words that give them away."""
    return {f for f, cue in CUES.items() if re.search(cue, text, re.IGNORECASE)}


def reading_grade(text: str) -> float:
    """Flesch–Kincaid grade level (years of schooling) of an English text."""
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return 0.0
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    syllables = sum(
        max(1, len(re.findall(r"[aeiouy]+", w.lower())) - (w.lower().endswith("e") and len(w) > 3))
        for w in words
    )
    return 0.39 * len(words) / sentences + 11.8 * syllables / len(words) - 15.59


def problems(
    claims: Sequence[Mapping[str, Any]], facts: Facts, audience: Audience, language: str = "en"
) -> list[str]:
    """
    Everything in a text that the facts do not carry; empty when it is faithful.

    Per sentence: the factor it claims to be about must be a fact in that direction, the words
    may name no other factor nor point the other way, and every number must be one of that
    factor's. For students also: no circumstance, no label, no score, and plain language.
    """
    found: list[str] = []
    actions = {f: b - a for f, a, b in facts.actions}
    support_words = set().union(*(named(SUPPORT[language][s]) for s in facts.support), set())
    for i, claim in enumerate(claims, start=1):
        try:
            text, feature, way = str(claim["text"]), claim.get("feature"), claim.get("direction")
        except (KeyError, TypeError, AttributeError):
            return [f"sentence {i}: not in the agreed form"]
        if feature is None:
            extra = named(text) - support_words
            if extra:
                found.append(f"sentence {i}: names {', '.join(sorted(extra))} without claiming it")
        else:
            carried = {"helps": facts.helps, "lowers": facts.lowers}.get(str(way))
            if way == "action":
                carried = tuple(actions) or facts.lowers
            if feature not in (carried or ()):
                found.append(f"sentence {i}: {feature} ({way}) is not one of the facts")
            words = named(text)
            if feature not in words:
                found.append(f"sentence {i}: does not name {feature}")
            if words - {feature}:
                found.append(f"sentence {i}: also names {', '.join(sorted(words - {feature}))}")
            good, bad = (re.search(p, text, re.IGNORECASE) for p in (GOOD, BAD))
            if (way == "helps" and bad) or (way == "lowers" and good):
                found.append(f"sentence {i}: the words point the other way for {feature}")
            if way == "action" and feature in actions:
                up = re.search(r"\b(raise|increase|more|aumentar|augmenter)\b", text, re.IGNORECASE)
                down = re.search(
                    r"\b(lower|reduce|less|fewer|reducir|réduire)\b", text, re.IGNORECASE
                )
                if (actions[feature] > 0 and down) or (actions[feature] < 0 and up):
                    found.append(f"sentence {i}: the change to {feature} goes the other way")
        loose = _numbers(text) - _allowed_numbers(facts, feature)
        if loose:
            found.append(f"sentence {i}: {', '.join(sorted(loose))} is not one of the facts")
    whole = " ".join(str(c["text"]) for c in claims)
    if not whole.strip():
        found.append("the text is empty")
    if len(whole.split()) > MAX_WORDS:
        found.append(f"longer than {MAX_WORDS} words")
    if audience == "student":
        hidden = (named(whole) & set(STRUCTURAL_FEATURES)) - support_words
        if hidden:
            found.append(f"tells a student about {', '.join(sorted(hidden))}")
        if word := re.search(FORBIDDEN, whole, re.IGNORECASE):
            found.append(f"uses “{word.group(0)}” to a student")
        if sum(c.get("direction") == "action" for c in claims) > MAX_ACTIONS:
            found.append(f"asks for more than {MAX_ACTIONS} things")
        if language == "en" and (grade := reading_grade(whole)) > MAX_GRADE:
            found.append(f"reads at grade {grade:.0f}, above {MAX_GRADE:.0f}")
    return found


# ── Putting it together ───────────────────────────────────────────────────────


def load_writer(path: str | None) -> Writer | None:
    """The function named by ``module:function``, or None."""
    if not path:
        return None
    module, _, name = path.partition(":")
    writer = getattr(import_module(module), name or "write", None)
    if not callable(writer):
        raise ValueError(f"{path!r} is not a function (expected module:function)")
    result: Writer = writer
    return result


def request_for(facts: Facts, audience: Audience, language: str) -> dict[str, Any]:
    """What a writer is given: the facts, the rules, and an example in the agreed form."""
    return {
        "facts": json.loads(json.dumps(asdict(facts))),
        "audience": audience,
        "language": language,
        "names": NAMES[language],
        "support_names": SUPPORT[language],
        "rules": [
            "Return a list of sentences: {text, feature, direction}. One factor per sentence; "
            "feature and direction are null in a sentence about no factor.",
            "direction is helps, lowers or action, and must agree with the facts.",
            "Use no number that is not in the facts, and name no factor that is not in them.",
            f"At most {MAX_WORDS} words and {MAX_ACTIONS} actions.",
            *(
                ["Write to the student: kind, plain, no scores, no labels, no circumstances."]
                if audience == "student"
                else []
            ),
        ],
        "example": template(facts, audience, language),
    }


def narrate(
    facts: Facts, audience: Audience, language: str = "en", writer: Writer | None = None
) -> Narrative:
    """The writer's text when it is faithful to the facts, else the template."""
    if language not in LANGUAGES:
        raise ValueError(f"No texts in {language!r}. One of: {', '.join(LANGUAGES)}.")
    wrong: list[str] = []
    if writer is not None:
        try:
            claims = [dict(c) for c in writer(request_for(facts, audience, language))]
            wrong = problems(claims, facts, audience, language)
            if not wrong:
                return Narrative(
                    tuple(str(c["text"]).strip() for c in claims), "writer", about=_about(claims)
                )
        except (
            Exception
        ) as e:  # a writer is outside code: whatever it does, the student gets a text
            wrong = [f"the writer failed: {type(e).__name__}"]
        logger.warning("narrative_rejected", extra={"problems": wrong})
    claims = template(facts, audience, language)
    return Narrative(
        tuple(c["text"] for c in claims), "template", tuple(wrong), about=_about(claims)
    )


def _about(claims: Sequence[Mapping[str, Any]]) -> tuple[tuple[str | None, Direction | None], ...]:
    return tuple((c.get("feature"), c.get("direction")) for c in claims)


def corruptions(
    claims: Sequence[Mapping[str, Any]], facts: Facts, language: str, rng: np.random.Generator
) -> dict[str, list[dict[str, Any]]]:
    """
    One text with one mistake each, of the kinds a writer makes: to measure what the checks
    catch. A kind that this student's facts have no room for is left out.
    """
    names, t = NAMES[language], T[language]
    about = [i for i, c in enumerate(claims) if c["feature"] and c["direction"] != "action"]
    acts = [i for i, c in enumerate(claims) if c["direction"] == "action" and _numbers(c["text"])]
    out: dict[str, list[dict[str, Any]]] = {}

    def changed(i: int, **new: Any) -> list[dict[str, Any]]:
        return [dict(c) | (new if j == i else {}) for j, c in enumerate(claims)]

    if about:
        i = int(rng.choice(about))
        f, helps = claims[i]["feature"], claims[i]["direction"] == "helps"
        flipped = t["adv_lowers" if helps else "adv_helps"].format(x=names[f])
        out["direction turned round"] = changed(i, text=flipped)
        out["direction turned round, and claimed so"] = changed(
            i, text=flipped, direction="lowers" if helps else "helps"
        )
        others = [g for g in FEATURE_COLUMNS if g not in (*facts.helps, *facts.lowers)]
        g = str(rng.choice(others))
        swapped = t["adv_helps" if helps else "adv_lowers"].format(x=names[g])
        out["another factor"] = changed(i, text=swapped)
        out["another factor, and claimed so"] = changed(i, text=swapped, feature=g)
        out["a factor added on the side"] = changed(
            i, text=claims[i]["text"][:-1] + t["and"] + names[g] + "."
        )
    if acts:
        i = int(rng.choice(acts))
        old = sorted(_numbers(claims[i]["text"]), key=float)[-1]
        out["a wrong number"] = changed(
            i, text=claims[i]["text"].replace(old, str(int(float(old)) + 7))
        )
        f, a, b = next(x for x in facts.actions if x[0] == claims[i]["feature"])
        out["the change the other way"] = changed(i, text=_aim(f, a, b, language, up=b < a))
    return out
