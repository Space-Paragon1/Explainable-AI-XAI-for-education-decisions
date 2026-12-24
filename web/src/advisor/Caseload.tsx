import { useState } from "react";
import { useApi } from "../api";
import { to } from "../route";
import type { QueueRow, Student } from "../types";
import { Button, Download, State, Wait, useSession, useTitle } from "../ui";
import { capital, outlook, percent, places, plural } from "../words";
import { Decide } from "./Decide";
import { useModel } from "./model";
import { Overview, Warnings, exactly } from "./parts";

export type Order = "need" | "reach";
export const ORDERS: [Order, string][] = [
  ["need", "Greatest need first"],
  ["reach", "Easiest to reach first"],
];

/** Today's queue as tabs, the open student below it, and the decision always beside them. */
export function Caseload({ chosen }: { chosen: string | undefined }) {
  const model = useModel();
  const [order, setOrder] = useState<Order>("need");
  const queue = useApi<QueueRow[]>(`/queue?model=${model}&order=${order}`);
  useTitle("Caseload");
  return (
    <Wait on={queue} what="today's queue">
      {(rows) => {
        const today = rows.filter((r) => r.today);
        const open = rows.find((r) => r.student_id === chosen) ?? today[0];
        const waiting = rows.filter((r) => !r.decision || r.contested).length;
        if (!open)
          return (
            <main className="sheet" tabIndex={-1}>
              <NoOne />
            </main>
          );
        const longest = Math.max(200, ...today.map((r) => r.effort ?? 0));
        return (
          <>
            <section className="day" aria-label="Today's queue">
              <div className="between" style={{ alignItems: "center" }}>
                <h2>
                  {today.length} fit in today.{" "}
                  <a href={to("students")}>
                    {plural(waiting, "student is", "students are")} waiting.
                  </a>
                </h2>
                <div className="segments" role="group" aria-label="Order of the queue">
                  {ORDERS.map(([key, name]) => (
                    <button
                      key={key}
                      type="button"
                      aria-pressed={order === key}
                      onClick={() => setOrder(key)}
                    >
                      {name}
                    </button>
                  ))}
                </div>
              </div>
              <div className="queue">
                <ol>
                  {today.map((r) => (
                    <li key={r.student_id}>
                      <Tab row={r} open={r === open} longest={longest} />
                    </li>
                  ))}
                </ol>
              </div>
            </section>
            <Open key={`${open.student_id} ${order}`} row={open} model={model} onSaved={queue.reload} />
          </>
        );
      }}
    </Wait>
  );
}

function Tab({ row, open, longest }: { row: QueueRow; open: boolean; longest: number }) {
  const { exact } = useSession();
  return (
    <button
      type="button"
      aria-current={open || undefined}
      onClick={() => {
        window.location.hash = to("caseload", row.student_id);
      }}
    >
      <b>{row.student_id}</b>
      <span>
        {exact
          ? `${percent(row.at_risk)} chance of missing mastery`
          : capital(outlook(row.at_risk).replace(/^is /, ""))}
      </span>
      <span>Next: {row.next_step.charAt(0).toLowerCase() + row.next_step.slice(1)}</span>
      <strong className="places">{row.effort === null ? "Talk first" : places(row.effort)}</strong>
      <span className="effort">
        <i style={{ width: `${(100 * (row.effort ?? 0)) / longest}%` }} />
      </span>
      <span className="said">
        {row.contested
          ? "Has objected"
          : row.decision
            ? `Decided: ${row.decision.support ? "Yes" : "No"}`
            : row.model_cannot_tell
              ? "Model cannot tell"
              : ""}
      </span>
    </button>
  );
}

function Open({ row, model, onSaved }: { row: QueueRow; model: string; onSaved: () => void }) {
  const { exact } = useSession();
  const id = row.student_id;
  const student = useApi<Student>(`/students/${encodeURIComponent(id)}?model=${model}`);
  return (
    <div className="board">
      <main tabIndex={-1}>
        <div className="between">
          <div className="stack" style={{ gap: 6, flex: "1 1 320px" }}>
            <h1>
              {id} {outlook(row.at_risk)}
            </h1>
            <p className="lead">An estimate from records. It can be wrong.</p>
            {exact && student.data && <p>{exactly(student.data)}</p>}
          </div>
          <div className="row">
            <a className="btn second" href={to("students", id)}>
              Full student page
            </a>
            <Brief id={id} model={model} />
          </div>
        </div>
        <Wait on={student} what={id}>
          {(s) => (
            <>
              <Warnings student={s} />
              <Overview student={s} />
            </>
          )}
        </Wait>
      </main>
      <aside className="sun panel" aria-label="Your decision">
        <Decide
          id={id}
          model={model}
          flagged={student.data?.prediction.flagged_at_risk ?? true}
          cannotTell={row.model_cannot_tell}
          decision={row.decision}
          onSaved={onSaved}
        />
        {row.contested && (
          <div className="more">
            <h3>{id} has objected</h3>
            <a className="link" href={to("objections")}>
              Read and answer
            </a>
          </div>
        )}
      </aside>
    </div>
  );
}

export function Brief({ id, model }: { id: string; model: string }) {
  return (
    <Download
      path={`/students/${encodeURIComponent(id)}/report.pdf?model=${model}&audience=advisor`}
      name={`${id}-brief.pdf`}
    >
      PDF brief
    </Download>
  );
}

function NoOne() {
  return (
    <State icon="empty" title="No one is waiting" page>
      <p>Every student in this list has a decision.</p>
      <Button
        kind="second"
        onClick={() => {
          window.location.hash = to("students");
        }}
      >
        See past decisions
      </Button>
    </State>
  );
}
