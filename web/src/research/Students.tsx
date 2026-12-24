import { Fragment, useState } from "react";
import { Weeks } from "../advisor/Weeks";
import { changesOf, exactly, useFind } from "../advisor/parts";
import { suggested } from "../advisor/model";
import { useApi } from "../api";
import { AXES } from "../equity/groups";
import { to } from "../route";
import type { Flagged, Model, Reason, Student } from "../types";
import { Button, Wait } from "../ui";
import { NAMES, groupName, inWords, value } from "../words";
import { Card, Export, Table } from "./Research";

const PAGE = 10;

export function Students({ model, chosen }: { model: Model; chosen: string | undefined }) {
  const flagged = useApi<Flagged[]>(`/flagged?model=${model.name}`);
  const find = useFind();
  const [group, setGroup] = useState("");
  const [page, setPage] = useState(0);
  return (
    <Wait on={flagged} what="the students">
      {(rows) => {
        const kept = rows.filter(
          (r) => find.fits(r.student_id) && (!group || r.groups.includes(group)),
        );
        const shown = kept.slice(page * PAGE, (page + 1) * PAGE);
        const open = chosen ?? shown[0]?.student_id;
        const first = rows[0];
        return (
          <main className="sheet dense" tabIndex={-1}>
            <div className="between">
              <h1>One student through every lens</h1>
              <Export
                name={`students-${model.name}`}
                rows={() => kept.map((r) => ({ ...r, groups: r.groups.join("; ") }))}
              />
            </div>
            <div className="cards" style={{ alignItems: "flex-start" }}>
              <Card
                title={
                  first
                    ? `${rows.length} students below the threshold of ${(first.p_mastery + first.below_by).toFixed(2)}`
                    : "No student is below the threshold"
                }
              >
                <div className="row" style={{ alignItems: "flex-end" }}>
                  <label className="field small">
                    Find
                    <input
                      type="search"
                      placeholder="S00000"
                      value={find.text}
                      onChange={(e) => {
                        find.setText(e.target.value);
                        setPage(0);
                      }}
                    />
                  </label>
                  <label className="field small">
                    Group
                    <select
                      value={group}
                      onChange={(e) => {
                        setGroup(e.target.value);
                        setPage(0);
                      }}
                    >
                      <option value="">All groups</option>
                      {AXES.flatMap(([, , groups]) => groups).map((g) => (
                        <option key={g} value={g}>
                          {groupName(g)}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <Table
                  label="Students"
                  head={["Student", "P(mastery)", "Below by", "Effort", "Next step"]}
                >
                  {shown.map((r) => (
                    <tr key={r.student_id} className={r.student_id === open ? "chosen" : ""}>
                      <th scope="row">
                        <a
                          href={to("research", "students", r.student_id)}
                          aria-current={r.student_id === open || undefined}
                        >
                          {r.student_id}
                        </a>
                      </th>
                      <td>{r.p_mastery.toFixed(2)}</td>
                      <td>{r.below_by.toFixed(2)}</td>
                      <td>{r.effort === null ? "No plan" : Math.round(r.effort)}</td>
                      <td>
                        {r.next_step}
                        {r.model_cannot_tell && <small>The model cannot tell</small>}
                      </td>
                    </tr>
                  ))}
                </Table>
                <div className="between" style={{ alignItems: "center" }}>
                  <p role="status" className="muted">
                    {kept.length
                      ? `Rows ${page * PAGE + 1} to ${page * PAGE + shown.length} of ${kept.length}`
                      : "No student matches."}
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
              </Card>
              {open && <Lenses key={open} id={open} model={model} />}
            </div>
          </main>
        );
      }}
    </Wait>
  );
}

function Lenses({ id, model }: { id: string; model: Model }) {
  const student = useApi<Student>(`/students/${encodeURIComponent(id)}?model=${model.name}`);
  return (
    <div className="stack" style={{ flex: "1 1 min(540px, 100%)", minWidth: 0, gap: 16 }}>
      <Wait on={student} what={id}>
        {(s) => {
          const { plan, withSupport } = suggested(s.advice);
          const goals = new Map(plan ? changesOf(plan.changes) : []);
          return (
            <>
              <Card title={`${id}: record, start with support, and goal`}>
                <p className="muted">{exactly(s)}</p>
                <Table label="Record" head={["Feature", "Today", "With support", "Goal", "Typical"]}>
                  {s.record.map((r) => {
                    const goal = goals.get(r.feature);
                    const helped = withSupport && value(r.feature, r.with_support) !== value(r.feature, r.value);
                    return (
                      <tr key={r.feature}>
                        <th scope="row">{NAMES[r.feature]}</th>
                        <td>{value(r.feature, r.value)}</td>
                        <td>{helped ? value(r.feature, r.with_support) : ""}</td>
                        <td>{goal && <strong>{value(r.feature, goal.to)}</strong>}</td>
                        <td>{value(r.feature, r.typical)}</td>
                      </tr>
                    );
                  })}
                </Table>
              </Card>
              <Card title="Contribution of each feature">
                <Contributions reasons={s.reasons} student={s} />
              </Card>
              {s.weeks.length > 0 && (
                <Card title="Week by week">
                  <Weeks weeks={s.weeks} name={id} />
                </Card>
              )}
            </>
          );
        }}
      </Wait>
    </div>
  );
}

/** Bars from the middle: left lowers the chance of mastery, right raises it. */
function Contributions({ reasons, student }: { reasons: Reason[]; student: Student }) {
  const reach = Math.max(1e-6, ...reasons.map((r) => Math.abs(r.effect) + (r.margin ?? 0)));
  const at = (v: number) => 50 + (50 * v) / reach;
  const record = new Map(student.record.map((r) => [r.feature, r.value]));
  return (
    <>
      <div className="effect">
        {reasons.map((r) => (
          <Fragment key={r.feature}>
            <span>
              {NAMES[r.feature]}
              <span className="sr">, {inWords(r.feature, record.get(r.feature) ?? null)}</span>
            </span>
            <span className="lane" aria-hidden="true">
              <i
                className={r.effect < 0 ? "down" : "up"}
                style={{ left: `${Math.min(50, at(r.effect))}%`, width: `${Math.abs(at(r.effect) - 50)}%` }}
              />
              {r.margin !== null && (
                <b
                  style={{
                    left: `${at(r.effect - r.margin)}%`,
                    width: `${at(r.margin) - at(-r.margin)}%`,
                  }}
                />
              )}
            </span>
            <span>
              {signed(r.effect)}
              {r.margin !== null && ` ± ${r.margin.toFixed(2)}`}
            </span>
          </Fragment>
        ))}
      </div>
      <p className="muted">
        In log-odds of mastery, against an average student. Dark bars to the left lower the chance,
        light bars to the right raise it. The thin line is how far a value moves when the model is
        trained again.
      </p>
    </>
  );
}
export const signed = (v: number, digits = 2) =>
  `${v < 0 ? "\u2212" : "+"}${Math.abs(v).toFixed(digits)}`;
