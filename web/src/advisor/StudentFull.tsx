import { useApi } from "../api";
import { Icon } from "../icons";
import { to } from "../route";
import type { Contest, Decision, QueueRow, Student } from "../types";
import { Scroll, Wait, useSession, useTitle } from "../ui";
import { NAMES, REASONS, comparison, day, inWords, outlook, value } from "../words";
import { Brief } from "./Caseload";
import { Decide } from "./Decide";
import { WhatIf } from "./WhatIf";
import { Weeks } from "./Weeks";
import { mainReasons, suggested, useModel } from "./model";
import {
  JumpTo,
  NoPlan,
  PlanNotes,
  SupportList,
  UNCERTAIN,
  Uncertain,
  Warnings,
  changesOf,
  effortText,
  exactly,
} from "./parts";

export function StudentFull({ id }: { id: string }) {
  const model = useModel();
  const queue = useApi<QueueRow[]>(`/queue?model=${model}`);
  const student = useApi<Student>(`/students/${encodeURIComponent(id)}?model=${model}`);
  useTitle(id);
  const today = queue.data?.filter((r) => r.today) ?? [];
  const place = today.findIndex((r) => r.student_id === id);
  return (
    <>
      <nav className="under-top" aria-label="Back">
        <a className="link" href={place < 0 ? to("students") : to("caseload", id)}>
          <Icon name="back" />
          {place < 0 ? "All students" : "Today's list"}
        </a>
        {place >= 0 && (
          <span>
            Student {place + 1} of today's {today.length}
          </span>
        )}
      </nav>
      <Wait on={student} what={id}>
        {(s) => (
          <div className="board">
            <Details student={s} />
            <aside className="sun" aria-label="Your decision">
              <div className="panel" style={{ position: "sticky", top: 0 }}>
                <Decide
                  id={id}
                  model={model}
                  flagged={s.prediction.flagged_at_risk}
                  cannotTell={
                    s.prediction.flagged_at_risk &&
                    (s.prediction.conformal?.refer_to_human ?? false)
                  }
                  decision={s.decisions?.[0] ?? null}
                  onSaved={student.reload}
                />
                <Objection contests={s.contests ?? []} />
                <Earlier decisions={s.decisions ?? []} />
              </div>
            </aside>
          </div>
        )}
      </Wait>
    </>
  );
}

function Details({ student: s }: { student: Student }) {
  const { exact } = useSession();
  const reasons = mainReasons(s);
  const known = s.record.filter(
    (r) =>
      ["attendance_rate", "practice_completion_rate", "days_since_last_activity"].includes(
        r.feature,
      ) && !reasons.some((x) => x.feature === r.feature),
  );
  const { plan, withSupport, enough } = suggested(s.advice);
  const changes = plan ? changesOf(plan.changes) : [];
  const row = (f: string) => s.record.find((r) => r.feature === f);
  return (
    <main className="full" tabIndex={-1}>
      <div className="stack" style={{ gap: 10 }}>
        <div className="between">
          <h1>
            {s.student_id}{" "}
            {s.prediction.flagged_at_risk
              ? outlook(s.prediction.at_risk_probability)
              : "is on track, says the model"}
          </h1>
          <Brief id={s.student_id} model={s.model} />
        </div>
        <p className="lead">
          An estimate from records. It can be wrong, and it does not know what you know.
        </p>
        <details open={exact || undefined}>
          <summary>Show exact numbers</summary>
          <p>{exactly(s)}</p>
        </details>
        <nav aria-label="On this page" className="row" style={{ gap: "0 24px" }}>
          <JumpTo id="why">Reasons</JumpTo>
          {s.weeks.length > 0 && <JumpTo id="weeks">Week by week</JumpTo>}
          <JumpTo id="change">What to change</JumpTo>
          <JumpTo id="what-if">What if</JumpTo>
          <a className="link" href={to("page", s.student_id)}>
            What the student sees
          </a>
        </nav>
      </div>
      <Warnings student={s} />
      {known.length > 0 && (
        <ul className="facts" aria-label="At a glance">
          {known.map((r) => (
            <li key={r.feature}>
              <strong>{value(r.feature, r.value)}</strong>
              {r.feature === "days_since_last_activity"
                ? "since last active"
                : NAMES[r.feature].toLowerCase()}
            </li>
          ))}
        </ul>
      )}

      <section id="why" tabIndex={-1}>
        <h2 className="section-title">Why the model says this</h2>
        <ul className="reasons">
          {reasons.map((r) => (
            <li key={r.feature}>
              <div className="big">{value(r.feature, r.row.value)}</div>
              <strong>{NAMES[r.feature]}</strong>
              <p className="muted">
                {r.row.value === null
                  ? "No record of this."
                  : comparison(r.feature, r.row.typical)}
              </p>
              {r.firm === false && <Uncertain />}
            </li>
          ))}
        </ul>
        {reasons.length === 0 && <p>No single record counts against this student.</p>}
        {reasons.some((r) => r.firm === false) && <p className="muted">{UNCERTAIN}</p>}
      </section>

      {s.weeks.length > 0 && (
        <section id="weeks" tabIndex={-1}>
          <h2 className="section-title">Week by week</h2>
          <Weeks weeks={s.weeks} name={s.student_id} />
        </section>
      )}

      <section id="change" tabIndex={-1}>
        <h2 className="section-title">What to change</h2>
        <h3>First, what we can do</h3>
        {s.advice?.support.length ? (
          <SupportList items={s.advice.support} wide />
        ) : (
          <p>The records show no need for a laptop, tutoring or flexible deadlines.</p>
        )}
        <h3>{withSupport ? "Then, with that support" : "Then, what the student could change"}</h3>
        {enough && <p>That support alone would be enough. Nothing is asked of the student.</p>}
        {plan && (
          <>
            <Scroll label="The plan">
              <table style={{ minWidth: 480, fontSize: 16 }}>
                <thead>
                  <tr>
                    <th scope="col">What changes</th>
                    <th scope="col">Today</th>
                    {withSupport && <th scope="col">Start, with support</th>}
                    <th scope="col">Goal</th>
                  </tr>
                </thead>
                <tbody>
                  {changes.map(([f, c]) => (
                    <tr key={f}>
                      <th scope="row">{NAMES[f]}</th>
                      <td>{inWords(f, row(f)?.value ?? null)}</td>
                      {withSupport && <td>{inWords(f, c.from)}</td>}
                      <td>
                        <strong>{inWords(f, c.to)}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
            <p className="muted">{effortText(plan.effort, changes.length)}</p>
          </>
        )}
        {!plan && !enough && s.advice && (
          <NoPlan>
            <JumpTo id="what-if">Try a plan yourself</JumpTo>
          </NoPlan>
        )}
        {!s.advice && <p>The model does not suggest support, so there is no plan.</p>}
        <PlanNotes student={s} />
      </section>

      <section id="what-if" tabIndex={-1}>
        <h2 className="section-title">What if?</h2>
        <WhatIf student={s} />
      </section>
    </main>
  );
}

function Objection({ contests }: { contests: Contest[] }) {
  const open = contests.find((c) => !c.answer);
  const last = open ?? contests[0];
  return (
    <div className="more">
      <h3>This student's objection</h3>
      {last ? (
        <>
          <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
            {last.note || "A record is wrong."}
          </p>
          <p>
            Sent {day(last.at)}. {open ? "Not answered yet." : "Answered."}
          </p>
          <a className="link" href={to("objections", last.id)}>
            {open ? "Read and answer" : "Read the answer"}
          </a>
        </>
      ) : (
        <p>None.</p>
      )}
    </div>
  );
}

function Earlier({ decisions }: { decisions: Decision[] }) {
  const why = new Map(REASONS);
  return (
    <div className="more">
      <h3>Earlier decisions</h3>
      {decisions.length === 0 && <p>None.</p>}
      <ul className="stack">
        {decisions.map((d) => (
          <li key={d.id}>
            {day(d.at)}: {d.support ? "gets support" : "no support for now"}
            {d.reason ? `. ${why.get(d.reason) ?? d.reason}` : ""}
            {d.note ? `: ${d.note}` : ""}. By {d.by}.
          </li>
        ))}
      </ul>
    </div>
  );
}
