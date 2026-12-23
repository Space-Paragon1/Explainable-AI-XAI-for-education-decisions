"""
context.py — What every dashboard page needs: the service, the sidebar selection
and the current student.

The entry script (``dashboard.py``) draws the sidebar once and stores the selection
in ``st.session_state``; each page calls ``get_context()`` to read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import FRIENDLY, MODEL_LABELS
from xai_ed.access import ROLE_LABELS, Caller
from xai_ed.casework import Casework
from xai_ed.confidence import StudentConfidence, is_firm
from xai_ed.config import ALL_MODELS, FEATURE_COLUMNS
from xai_ed.decision import decision_threshold
from xai_ed.service import SplitData, XaiService
from xai_ed.settings import Settings
from xai_ed.train_model import TrainedModel
from xai_ed.translator import risk_tier

MODEL_KEY = "selected_model"
STUDENT_KEY = "selected_student"
OPEN_KEY = "_open_student"
CALLER_KEY = "_xai_ed_caller"
VIEW_KEY = "view_as"


@st.cache_resource
def _service(data_dir: str, outputs_dir: str) -> XaiService:
    return XaiService(Settings(data_dir=data_dir, outputs_dir=outputs_dir))


def get_service() -> XaiService:
    """One cached service per artifact location (``XAI_ED_DATA_DIR`` / ``XAI_ED_OUTPUTS_DIR``)."""
    cfg = Settings()
    return _service(str(cfg.data_dir), str(cfg.outputs_dir))


@st.cache_resource
def _desk(data_dir: str, outputs_dir: str, keys: str | None) -> Casework:
    return Casework(_service(data_dir, outputs_dir))


def get_desk() -> Casework:
    """The part people add to: decisions, contests, monitoring, access (``xai_ed.casework``)."""
    cfg = Settings()
    keys = str(cfg.api_keys_file) if cfg.api_keys_file else None
    return _desk(str(cfg.data_dir), str(cfg.outputs_dir), keys)


def get_caller() -> Caller:
    """Who is using the dashboard, and in which role."""
    caller = st.session_state.get(CALLER_KEY)
    if caller is None:
        st.stop()
    return caller


def sign_in() -> Caller:
    """
    With a key file, ask for a key and take the role from it. Without one the dashboard is
    open, and the reader chooses whose view to look at.
    """
    keys = get_desk().keys
    if not keys.required:
        views = ["researcher", "advisor", "student", "equity"]
        role = st.sidebar.radio("View as", views, format_func=ROLE_LABELS.__getitem__, key=VIEW_KEY)
        st.session_state[CALLER_KEY] = Caller("local", role)
        return st.session_state[CALLER_KEY]
    caller = st.session_state.get(CALLER_KEY)
    # Ask the file again on every run, so that a revoked key stops working at once
    if caller is not None and any(
        (k["name"], k["role"], k["student_id"]) == (caller.name, caller.role, caller.student_id)
        for k in keys.names()
    ):
        st.sidebar.markdown(f"Signed in as **{caller.name}** ({ROLE_LABELS[caller.role]})")
        if st.sidebar.button("Sign out"):
            st.session_state.clear()
            st.rerun()
        return caller
    st.session_state.pop(CALLER_KEY, None)
    st.title("🎓 XAI-ED")
    with st.form("sign_in"):
        key = st.text_input("Access key", type="password", help="Your institution gives you one.")
        if st.form_submit_button("Sign in"):
            found = keys.caller(key.strip())
            get_desk().audit(caller=found.name if found else None, path="dashboard:sign-in")
            if found:
                st.session_state[CALLER_KEY] = found
                st.rerun()
            st.error("This key is not valid.")
    st.stop()


def seen(page: str, student_id: str) -> None:
    """Note once per visit who looked at which student."""
    if st.session_state.get("_seen") != (page, student_id):
        st.session_state["_seen"] = (page, student_id)
        caller = get_caller()
        get_desk().audit(
            caller=caller.name, role=caller.role, path=f"dashboard:{page}", student_id=student_id
        )


def load_metrics() -> dict[str, Any]:
    return get_service().metrics()


def student_shap(model_name: str, student_id: str, x_row: pd.DataFrame):
    """(SHAP values aligned with FEATURE_COLUMNS, base value, "stored" | "live")."""
    return get_service().student_shap(model_name, student_id, x_row)


def student_confidence(
    model_name: str, student_id: str, x_row: pd.DataFrame
) -> StudentConfidence | None:
    return get_service().student_confidence(model_name, student_id, x_row)


def confidence_note(confidence: StudentConfidence, values: np.ndarray) -> str:
    """How sure one student's explanation is, in words."""
    n, same = confidence.n_refits, confidence.same_main_reason
    k = get_service().settings.quality_top_k
    top = np.argsort(-np.abs(values), kind="stable")[:k]
    firm = is_firm(values, confidence.margin)
    main = FRIENDLY.get(FEATURE_COLUMNS[top[0]], FEATURE_COLUMNS[top[0]])
    verdict = (
        "a firm main reason"
        if same >= 0.8
        else "a fairly firm one"
        if same >= 0.5
        else "a weak one"
    )
    text = (
        f"**How sure is this?** The model was trained {n} more times, each on a different random "
        f"half of the students. {main} stayed the main reason in {round(same * n)} of {n}: "
        f"{verdict}."
    )
    if doubtful := [
        FRIENDLY.get(FEATURE_COLUMNS[j], FEATURE_COLUMNS[j]) for j in top if not firm[j]
    ]:
        text += (
            f" Of the top {k}, {', '.join(doubtful)} may as well push the other way "
            "(faded bars): do not act on that alone."
        )
    return text + (
        f" The lines are {confidence.level:.0%} ranges. They show how much the reasons depend on "
        "who was in the training data, not whether the model is right."
    )


def student_lime(model_name: str, student_id: str, p_mastery: float) -> np.ndarray | None:
    return get_service().student_lime(model_name, student_id, p_mastery)


def _over_courses(model_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the quality stage's settings, this model's results over the fresh courses), or empty."""
    quality = get_service().explanation_quality()
    model = quality.get("models", {}).get(model_name, {})
    return quality.get("evaluation", {}), model.get("courses", {}).get("hand_set") or {}


def explanation_note(model_name: str) -> str | None:
    """How far this model's explanations can be trusted, where the truth is known."""
    ev, courses = _over_courses(model_name)
    if not courses:
        return None
    n, k = ev["courses"]["n"], ev["top_k"]
    wrong, tau = courses["wrong_reason"]["mean"], courses["rank_correlation"]["mean"]
    same = courses["same_for_everyone"]["mean"]
    beats = (
        "closer to the truth than one list of reasons for everyone would"
        if tau > same
        else "no closer to the truth than one list of reasons for everyone would"
    )
    return (
        f"**How far to trust this.** On {n} simulated courses, where the true effects are "
        f"known, {wrong:.0%} of students got at least one wrong reason among this model's top "
        f"{k}, and its SHAP values ranked the features {beats} (τ {tau:.2f} against "
        f"{same:.2f}). See Explanation Quality."
    )


def advice_note(model_name: str) -> str | None:
    """What this model's advice has been worth, where the truth is known."""
    ev, courses = _over_courses(model_name)
    if "delivered" not in courses:
        return None
    promised, true = courses["promised"]["mean"], courses["true_gain"]["mean"]
    return (
        f"**What this advice is worth.** The model only knows what would change its own "
        f"prediction. On {ev['courses']['n']} simulated courses, advice from this model "
        f"promised a rise of {promised:.2f} in P(mastery) and truly gave {true:.2f} "
        f"({courses['delivered']['mean']:.0%} of the promise; random advice gave "
        f"{courses['random_gain']['mean']:.2f}). See Explanation Quality."
    )


@dataclass(frozen=True)
class Context:
    model_name: str
    trained: TrainedModel
    data: SplitData
    student_id: str

    @property
    def pipeline(self) -> Any:
        return self.trained.pipeline

    @property
    def df_train(self) -> pd.DataFrame:
        return self.data.train_df

    @property
    def df_test(self) -> pd.DataFrame:
        return self.data.test_df

    @property
    def X_test(self) -> pd.DataFrame:
        return self.data.X_test

    @property
    def y_test(self) -> pd.Series:
        return self.data.y_test

    @property
    def demo_test(self) -> pd.DataFrame | None:
        return self.data.demo_test

    @property
    def n_students(self) -> int:
        return len(self.df_test)

    @property
    def test_ids(self) -> list[str]:
        return sorted(self.X_test.index)

    @property
    def threshold(self) -> float:
        return decision_threshold(self.pipeline)

    @property
    def student_df(self) -> pd.DataFrame:
        return self.X_test.loc[[self.student_id]]

    @property
    def student_row(self) -> pd.Series:
        return self.student_df.iloc[0]

    @property
    def student_true(self) -> int:
        return int(self.y_test.loc[self.student_id])

    @property
    def student_prob(self) -> float:
        return float(self.pipeline.predict_proba(self.student_df)[:, 1][0])

    @property
    def student_pred(self) -> int:
        """1 = on track, 0 = flagged at risk."""
        return int(self.student_prob >= self.threshold)

    @property
    def student_tier(self) -> str:
        return risk_tier(self.student_prob, self.threshold)

    @property
    def student_conformal(self) -> dict[str, Any] | None:
        """The student's conformal prediction set and referral, as ``/predict`` returns it."""
        return get_service().prediction(self.model_name, self.student_df).get("conformal")


def open_student(student_id: str) -> None:
    """Have the sidebar of the next page start at this student."""
    st.session_state[OPEN_KEY] = student_id


def render_sidebar(pick_student: bool = True) -> Context:
    """Model and student pickers; stops the page when there is nothing to show."""
    svc = get_service()
    with st.sidebar:
        models = svc.models()
        available = [m for m in ALL_MODELS if m in models]
        if not available:
            st.error(
                f"No trained models found in `{svc.paths.models_dir}`.\n\n"
                "Run `make all` (or `xai-ed run`) first."
            )
            for name, err in svc.load_errors.items():
                st.warning(f"{name}: {err}")
            st.stop()

        data = svc.data()
        if data is None:
            st.error(f"No dataset at `{svc.paths.dataset_path}`. Run `make data` first.")
            st.stop()

        caller = st.session_state.get(CALLER_KEY)
        role = caller.role if caller is not None else "researcher"
        if role == "student":  # the institution chooses the model, not the student
            live = svc.settings.live_model
            model_name = live if live in available else available[0]
        else:
            model_name = st.selectbox(
                "Select Model",
                options=available,
                format_func=lambda n: MODEL_LABELS.get(n, n),
                key=MODEL_KEY,
            )
        test_ids = sorted(data.X_test.index)
        if role == "student" and caller is not None and caller.student_id is not None:
            test_ids = [i for i in test_ids if i == caller.student_id]
            if not test_ids:
                st.error("There is no record for you in this course.")
                st.stop()
        if role == "equity" or not pick_student or len(test_ids) == 1:
            student_id = test_ids[0]  # the page is about groups, about oneself, or has its own list
        else:
            opened = st.session_state.pop(OPEN_KEY, None)
            if opened in test_ids:
                st.session_state[STUDENT_KEY] = opened
            student_id = st.selectbox(
                "Student ID (test set)",
                options=test_ids,
                index=0,
                key=STUDENT_KEY,
                help="Type to search. Every explanation is looked up by this ID.",
            )
        ctx = Context(
            model_name=model_name,
            trained=models[model_name],
            data=data,
            student_id=student_id,
        )
        if role in ("student", "equity"):
            st.session_state["_xai_ed_context"] = ctx
            return ctx  # no thresholds or model details on a student's page
        st.markdown("---")
        st.markdown(f"**Test set size:** {ctx.n_students} students")
        st.markdown(f"**Model:** {MODEL_LABELS.get(model_name, model_name)}")
        st.markdown(f"**Flag threshold:** P(mastery) < {ctx.threshold:.3f}")
    st.session_state["_xai_ed_context"] = ctx
    return ctx


def get_context() -> Context:
    ctx = st.session_state.get("_xai_ed_context")
    if ctx is None:  # a page opened before the entry script ran
        ctx = render_sidebar()
    return ctx
