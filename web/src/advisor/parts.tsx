import { type ReactNode, useState } from "react";
import { Icon } from "../icons";
import type { Changes, Feature, Student, Support } from "../types";
import { Notice, State } from "../ui";
import { CAPTIONS, NAMES, SUPPORT, list, mention, percent, places, value } from "../words";
import { mainReasons, suggested } from "./model";

export function SupportList({ items, wide }: { items: Support[]; wide?: boolean }) {
  return (
    <ul className={wide ? "support wide" : "support"}>
      {items.map((s) => (
        <li key={s}>
          <Icon name={s} size={28} />
          {SUPPORT[s]}
        </li>
      ))}
    </ul>
  );
}

export function Uncertain() {
  return (
    <span className="badge dashed">
      <Icon name="info" size={15} />
      Uncertain
    </span>
  );
}
export const UNCERTAIN =
  "An uncertain reason changes when the model is run again. Treat it as a question to ask, not as a fact.";

/** What to know before trusting the estimate: it cannot tell, or a record is missing. */
export function Warnings({ student }: { student: Student }) {
  const missing = student.prediction.missing_features ?? [];
  return (
    <>
      {student.prediction.conformal?.refer_to_human && (
        <State icon="talk" title="The model cannot tell. Ask a person." inline>
          <p>
            This student is too close to call, so there is no suggestion. What you know counts most
            here: talk to the student or their teacher first.
          </p>
        </State>
      )}
      {missing.length > 0 && (
        <Notice icon="warning" look="sun">
          Missing from the records: {list(missing.map((f) => NAMES[f].toLowerCase()))}. The estimate
          was made without that, so trust it less. Check with the student or the course before you
          decide.
        </Notice>
      )}
    </>
  );
}

/** Records nobody should have to look for: the ones that are not among the main reasons. */
export function alsoKnown(student: Student, skip: Feature[]): string {
  const usual: Feature[] = [
    "attendance_rate",
    "practice_completion_rate",
    "days_since_last_activity",
    "avg_quiz_score",
    "study_time_min",
  ];
  return list(
    student.record
      .filter((r) => usual.includes(r.feature) && !skip.includes(r.feature))
      .sort((a, b) => usual.indexOf(a.feature) - usual.indexOf(b.feature))
      .slice(0, 3)
      .map((r) => mention(r.feature, r.value)),
  );
}

/** Start and goal of one change as two bars on the same scale. */
export function Goal({ feature, from, to }: { feature: Feature; from: number; to: number }) {
  const top = feature.endsWith("_rate") || feature === "prereq_mastery" ? 1 : Math.max(from, to);
  const unit = feature === "study_time_min" ? ", minutes a week" : "";
  const text = (v: number) => (feature === "study_time_min" ? v.toFixed(0) : value(feature, v));
  return (
    <div className="goal">
      <span>
        {NAMES[feature]}
        {unit}
      </span>
      {[from, to].map((v, i) => (
        <div key={i} className={i ? "end" : ""}>
          <i style={{ width: `${(80 * v) / top}%` }} />
          <span>
            <span className="sr">{i ? "Goal: " : "Start: "}</span>
            {text(v)}
          </span>
        </div>
      ))}
    </div>
  );
}
export const changesOf = (changes: Changes) =>
  Object.entries(changes) as [Feature, { from: number; to: number }][];

export const effortText = (effort: number, n: number) =>
  `Effort left is ${places(effort)}: how many places in the class the student would climb${
    n > 1 ? `, summed over ${n === 2 ? "both" : `all ${n}`} changes` : ""
  }.`;

export function NoPlan({ children }: { children?: ReactNode }) {
  return (
    <State icon="no_plan" title="No realistic plan found" inline>
      <p>
        The model found no set of changes that would be enough. This is a limit of the model, not of
        the student. Support can still help.
      </p>
      {children}
    </State>
  );
}

/** What the plan rests on, when that is less than it seems. */
export function PlanNotes({ student }: { student: Student }) {
  const { plan, withSupport } = suggested(student.advice);
  if (!plan) return null;
  return (
    <>
      {!plan.plausible && (
        <Notice icon="tutoring">
          Few students like this one have followed such a plan. Go through it with the student before
          you suggest it.
        </Notice>
      )}
      {!withSupport && !student.advice?.holds && (
        <Notice>
          Other versions of the model do not agree that this plan is enough. Treat it as a start.
        </Notice>
      )}
    </>
  );
}

/** Why, what the school can do, and what is left for the student. */
export function Overview({ student }: { student: Student }) {
  const reasons = mainReasons(student);
  const { plan, withSupport, enough } = suggested(student.advice);
  const help = student.advice?.support ?? [];
  const changes = plan ? changesOf(plan.changes) : [];
  return (
    <div className="columns">
      <section>
        <h2>Why</h2>
        {reasons.map((r) => (
          <div key={r.feature}>
            <div className="big">{value(r.feature, r.row.value)}</div>
            <div style={{ fontSize: 16 }}>
              {r.row.value === null ? NAMES[r.feature].toLowerCase() : CAPTIONS[r.feature]}
            </div>
            {r.firm === false && <Uncertain />}
          </div>
        ))}
        {reasons.length === 0 && <p>No single record counts against this student.</p>}
        {reasons.some((r) => r.firm === false) && <p className="muted">{UNCERTAIN}</p>}
        <p className="muted">Also known: {alsoKnown(student, reasons.map((r) => r.feature))}.</p>
      </section>
      <section>
        <h2>What we can do first</h2>
        {help.length ? (
          <SupportList items={help} />
        ) : (
          <p>The records show no need for a laptop, tutoring or flexible deadlines.</p>
        )}
      </section>
      <section>
        <h2>{withSupport ? "Then, with that support" : "What the student could change"}</h2>
        {enough && <p>That support alone would be enough. Nothing is asked of the student.</p>}
        {changes.map(([f, c]) => (
          <Goal key={f} feature={f} from={c.from} to={c.to} />
        ))}
        {plan && (
          <p className="muted">
            The first bar is the start, the second is the goal. {effortText(plan.effort, changes.length)}
          </p>
        )}
        {!plan && !enough && student.advice && <NoPlan />}
        {!student.advice && <p>The model does not suggest support, so there is no plan.</p>}
        <PlanNotes student={student} />
      </section>
    </div>
  );
}

/** "Exact estimate: 98% chance of missing mastery", for those who asked for numbers. */
export function exactly(student: Student): string {
  const p = student.prediction;
  const band = p.conformal?.refer_band;
  return `Chance of missing mastery ${percent(p.at_risk_probability)}. In model terms: P(mastery) ${p.mastery_probability.toFixed(2)}, ${
    p.flagged_at_risk ? "below" : "not below"
  } the threshold of ${p.decision_threshold.toFixed(2)}.${
    band
      ? ` Between ${band[0].toFixed(2)} and ${band[1].toFixed(2)} the model cannot tell at the ${percent(p.conformal?.level ?? 0)} level.`
      : ""
  }`;
}

export function JumpTo({ id, children }: { id: string; children: ReactNode }) {
  return (
    <button
      type="button"
      className="link"
      onClick={() => {
        const section = document.getElementById(id);
        section?.scrollIntoView();
        section?.focus({ preventScroll: true });
      }}
    >
      {children}
    </button>
  );
}

/** A box to look for a student by number. */
export function useFind() {
  const [text, setText] = useState("");
  return { text, setText, fits: (id: string) => id.toLowerCase().includes(text.trim().toLowerCase()) };
}
