import { useState } from "react";
import { useApi } from "../api";
import { Icon } from "../icons";
import { to } from "../route";
import type { QueueRow } from "../types";
import { Bar, Button, Wait, useSession, useTitle } from "../ui";
import { chance, day, percent, plural } from "../words";
import { ORDERS, type Order } from "./Caseload";
import { useModel } from "./model";
import { useFind } from "./parts";

const PAGE = 20;
const SHOW = [
  ["waiting", "Waiting"],
  ["decided", "Decided"],
  ["all", "All"],
] as const;

export function AllStudents() {
  const model = useModel();
  const { exact } = useSession();
  const [order, setOrder] = useState<Order>("need");
  const [step, setStep] = useState("");
  const [show, setShow] = useState<(typeof SHOW)[number][0]>("all");
  const [page, setPage] = useState(0);
  const find = useFind();
  const queue = useApi<QueueRow[]>(`/queue?model=${model}&order=${order}`);
  useTitle("All students");
  const first = <T,>(set: (v: T) => void) => (v: T) => {
    set(v);
    setPage(0);
  };
  return (
    <>
      <nav className="under-top" aria-label="Back">
        <a className="link" href={to("caseload")}>
          <Icon name="back" />
          Today's list
        </a>
      </nav>
      <Wait on={queue} what="the students">
        {(rows) => {
          const isWaiting = (r: QueueRow) => !r.decision || r.contested;
          const steps = [...new Set(rows.map((r) => r.next_step))].sort();
          const kept = rows.filter(
            (r) =>
              find.fits(r.student_id) &&
              (!step || r.next_step === step) &&
              (show === "all" || isWaiting(r) === (show === "waiting")),
          );
          const shown = kept.slice(page * PAGE, (page + 1) * PAGE);
          const longest = Math.max(1, ...rows.map((r) => r.effort ?? 0));
          return (
            <main className="sheet" tabIndex={-1}>
              <div className="between" style={{ alignItems: "flex-end" }}>
                <h1>
                  {plural(rows.filter(isWaiting).length, "student is", "students are")} waiting
                </h1>
                <div className="row" style={{ alignItems: "flex-end" }}>
                  <label className="field small">
                    Find a student
                    <input
                      type="search"
                      placeholder="S00000"
                      value={find.text}
                      onChange={(e) => first(find.setText)(e.target.value)}
                    />
                  </label>
                  <label className="field small">
                    Order
                    <select value={order} onChange={(e) => first(setOrder)(e.target.value as Order)}>
                      {ORDERS.map(([key, name]) => (
                        <option key={key} value={key}>
                          {name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field small">
                    Next step
                    <select value={step} onChange={(e) => first(setStep)(e.target.value)}>
                      <option value="">Any</option>
                      {steps.map((s) => (
                        <option key={s}>{s}</option>
                      ))}
                    </select>
                  </label>
                  <label className="field small">
                    Show
                    <select
                      value={show}
                      onChange={(e) => first(setShow)(e.target.value as typeof show)}
                    >
                      {SHOW.map(([key, name]) => (
                        <option key={key} value={key}>
                          {name}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              </div>
              <div className="scroll" tabIndex={0} role="region" aria-label="Students">
                <table style={{ minWidth: 760 }}>
                  <thead>
                    <tr>
                      <th scope="col">Student</th>
                      <th scope="col">Chance of missing mastery</th>
                      <th scope="col">Next step</th>
                      <th scope="col" style={{ width: "26%" }}>
                        Effort left, in places
                      </th>
                      <th scope="col">Your decision</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shown.map((r) => (
                      <tr key={r.student_id}>
                        <th scope="row">
                          <a href={to("students", r.student_id)}>{r.student_id}</a>
                        </th>
                        <td>
                          {exact ? percent(r.at_risk) : chance(r.at_risk)}
                          {r.model_cannot_tell && <small>The model cannot tell</small>}
                        </td>
                        <td>{r.next_step}</td>
                        <td>
                          {r.effort === null ? (
                            "Not known"
                          ) : (
                            <Bar share={r.effort} of={longest} look="thin">
                              {Math.round(r.effort)}
                            </Bar>
                          )}
                        </td>
                        <td>
                          {r.contested
                            ? "Has objected"
                            : r.decision
                              ? `${r.decision.support ? "Yes" : "No"}, ${day(r.decision.at)}`
                              : "Not decided yet"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="between" style={{ alignItems: "center" }}>
                <p role="status" className="muted">
                  {kept.length
                    ? `Rows ${page * PAGE + 1} to ${page * PAGE + shown.length} of ${kept.length}. Effort is how many places in the class the student would have to climb, summed over the changes.`
                    : "No student matches. Change the search or the filters."}
                </p>
                <div className="row">
                  <Button kind="second" disabled={page === 0} onClick={() => setPage(page - 1)}>
                    Previous
                  </Button>
                  <Button
                    kind="second"
                    disabled={(page + 1) * PAGE >= kept.length}
                    onClick={() => setPage(page + 1)}
                  >
                    Next
                  </Button>
                </div>
              </div>
            </main>
          );
        }}
      </Wait>
    </>
  );
}
