import { type Frame, Top } from "../App";
import { useApi } from "../api";
import { to } from "../route";
import type {
  Check,
  DecisionsByGroup,
  EffortRow,
  Equity as EquityData,
  Me,
} from "../types";
import { Bar, Download, Notice, State, Tabs, Wait, useSession, useTitle } from "../ui";
import { REASONS, day, groupName, list, percent, places, plural, points } from "../words";
import { AXES, HarmKey, HarmTable, bestFixes, fixName, gapText, headline, longestBar } from "./groups";

const TABS = [
  ["harm", "Who is harmed"],
  ["help", "What would help"],
  ["effort", "Whose effort"],
  ["classes", "New classes"],
  ["decisions", "People's decisions"],
] as const;

function modelOf(me: Me): { name: string; label: string } {
  const models = me.models ?? [];
  return models.find((m) => m.name === me.live_model) ?? models[0] ?? { name: me.live_model, label: me.live_model };
}

/** The equity officer sees groups and counts, never a student. */
export default function Equity({ rest, tools }: Frame) {
  const model = modelOf(useSession().me);
  const tab = TABS.find(([key]) => key === rest[0]) ?? TABS[0];
  useTitle(tab[1]);
  return (
    <div className="app">
      <Top nav={[["Equity review", "equity", "harm"]]} at="equity">
        <Download path={`/class/report.pdf?model=${model.name}`} name="class-report.pdf">
          Class report (PDF)
        </Download>
        {tools}
      </Top>
      <Tabs items={TABS.map(([key, name]) => [name, to("equity", key)])} at={to("equity", tab[0])} />
      {tab[0] === "harm" && <Harm model={model} />}
      {tab[0] === "help" && <Help live={model.label} />}
      {tab[0] === "effort" && <Effort model={model.name} />}
      {tab[0] === "classes" && <Classes model={model.name} />}
      {tab[0] === "decisions" && <Decisions model={model.name} />}
    </div>
  );
}

function Harm({ model }: { model: { name: string; label: string } }) {
  const equity = useApi<EquityData>("/equity");
  const { me } = useSession();
  return (
    <Wait on={equity} what="the equity check">
      {(data) => {
        const own = data.models[model.name];
        if (!own) return <NotRun what={`the ${model.label} model`} command="equity" />;
        const longest = longestBar(own);
        return (
          <main className="sheet" tabIndex={-1}>
            <div className="stack" style={{ maxWidth: 900 }}>
              <h1>{headline(own)}</h1>
              <p className="lead" style={{ fontSize: 17 }}>
                Two different harms can fall on different groups, so one fix may not help both.
              </p>
            </div>
            <HarmKey />
            {AXES.map(([axis, name, order]) => (
              <section key={axis} className="stack">
                <h2>{name}</h2>
                <HarmTable name={name} groups={own.axes[axis]?.groups ?? {}} order={order} longest={longest} />
                <p className="muted">
                  Widest gap in missed support: {gapText(own.axes[axis]?.gaps.missed_support)}. In
                  needless flags: {gapText(own.axes[axis]?.gaps.stigma)}.
                </p>
              </section>
            ))}
            <Notice>
              Based on {data.evaluation.n_audit} {me.simulated ? "simulated " : ""}students and the{" "}
              {model.label} model. The groups are small, so a gap of a few points may be chance.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

const TESTED: Record<string, string> = { logreg: "logistic regression", xgb: "XGBoost" };

function Help({ live }: { live: string }) {
  const equity = useApi<EquityData>("/equity");
  return (
    <Wait on={equity} what="the options">
      {(data) => {
        const [tested, all] = Object.entries(data.mitigation.courses)[0] ?? ["", []];
        const fixes = bestFixes(all);
        const none = fixes.find((f) => f.method === "none");
        if (!none) return <NotRun what="the options" command="equity" />;
        const tried = fixes.filter((f) => f !== none);
        const smallest = tried.reduce((a, b) => (b.gap_ses_index.mean < a.gap_ses_index.mean ? b : a), none);
        const cheapest = tried
          .filter((f) => f.gap_ses_index.mean < none.gap_ses_index.mean)
          .reduce<typeof none | null>((a, b) => (!a || b.mean_harm.mean < a.mean_harm.mean ? b : a), null);
        const costliest = fixes.every((f) => f.mean_harm.mean <= smallest.mean_harm.mean);
        const allNarrow = tried.every((f) => f.gap_ses_index.mean < none.gap_ses_index.mean);
        const wide = Math.max(...fixes.flatMap((f) => [f.gap_ses_index.mean, f.mean_harm.mean]));
        return (
          <main className="sheet" tabIndex={-1}>
            <div className="stack" style={{ maxWidth: 900 }}>
              <h1>
                {allNarrow ? "Every option narrows the gap." : "Not every option narrows the gap."}{" "}
                {smallest !== none && costliest && "The strongest one costs the most in average harm."}
              </h1>
              <p className="lead" style={{ fontSize: 17 }}>
                Compare how much each option closes the gap between SES groups with what it does to
                average harm.
              </p>
            </div>
            <div className="scroll" tabIndex={0} role="region" aria-label="Options">
              <table style={{ minWidth: 620 }}>
                <thead>
                  <tr>
                    <th scope="col">Option</th>
                    <th scope="col" style={{ width: "35%" }}>
                      Gap between SES groups, in points
                    </th>
                    <th scope="col" style={{ width: "35%" }}>
                      Average harm, in points
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {fixes.map((f) => (
                    <tr key={f.method}>
                      <th scope="row">{fixName(f)}</th>
                      {[f.gap_ses_index, f.mean_harm].map((m, i) => (
                        <td key={i}>
                          <Bar share={m.mean} of={wide} look={i ? "pale" : ""}>
                            {points(m.mean)}
                          </Bar>
                          <small>
                            {points(m.interval[0])} to {points(m.interval[1])}
                          </small>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="takeaways">
              {cheapest && (
                <div>
                  <strong>Smallest cost</strong>
                  <p>
                    {fixName(cheapest)}: the gap goes from {points(none.gap_ses_index.mean)} to{" "}
                    {points(cheapest.gap_ses_index.mean)}, and average harm from{" "}
                    {points(none.mean_harm.mean)} to {points(cheapest.mean_harm.mean)}.
                  </p>
                </div>
              )}
              {smallest !== none && (
                <div>
                  <strong>Smallest gap</strong>
                  <p>
                    {fixName(smallest)}: the gap goes down to {points(smallest.gap_ses_index.mean)},
                    and average harm from {points(none.mean_harm.mean)} to{" "}
                    {points(smallest.mean_harm.mean)}.
                  </p>
                </div>
              )}
              <div>
                <strong>Who chooses</strong>
                <p>
                  The numbers show the trade. They do not say which harm matters more. People decide
                  that.
                </p>
              </div>
            </div>
            <Notice>
              Tested with {TESTED[tested] ?? tested}, not the {live} model on the first tab, so do not
              compare the two tabs number by number.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

function Effort({ model }: { model: string }) {
  const effort = useApi<EffortRow[]>(`/advice/effort?model=${model}`);
  return (
    <Wait on={effort} what="the effort by group">
      {(rows) => {
        const order = AXES.flatMap(([, , groups]) => groups);
        const known = order.flatMap((g) => rows.find((r) => r.group === g) ?? []);
        if (!known.length) return <NotRun what="the plans" command="advice" />;
        const told = known.filter((r) => r.effort !== null);
        const by = (axis: string) => told.filter((r) => r.axis === axis).sort((a, b) => (b.effort ?? 0) - (a.effort ?? 0));
        const [most] = by("ses_index");
        const least = by("ses_index").at(-1);
        const longest = Math.max(1, ...told.flatMap((r) => [r.effort ?? 0, r.effort_left ?? 0]));
        const alone = known.filter((r) => r.axis === "ses_index").reduce((n, r) => n + r.no_plan, 0);
        const bar = (v: number | null, look: string) =>
          v === null ? (
            "Too few to tell"
          ) : (
            <Bar share={v} of={longest} look={look}>
              {Math.round(v)}
            </Bar>
          );
        return (
          <main className="sheet" tabIndex={-1}>
            <div className="stack" style={{ maxWidth: 900 }}>
              <h1>
                {most && least && Math.round(most.effort ?? 0) > Math.round(least.effort ?? 0)
                  ? `${groupName(most.group)} students are asked to climb furthest: ${places(most.effort)}, against ${Math.round(least.effort ?? 0)} for ${groupName(least.group)} students.`
                  : "The plans ask about the same of every group."}
              </h1>
              <p className="lead" style={{ fontSize: 17 }}>
                Effort is how many places in the class a student would have to climb, summed over the
                changes. A fair plan does not ask more of one group.
              </p>
            </div>
            <div className="scroll" tabIndex={0} role="region" aria-label="Effort by group">
              <table style={{ minWidth: 640 }}>
                <thead>
                  <tr>
                    <th scope="col">Group</th>
                    <th scope="col">Students with a plan</th>
                    <th scope="col" style={{ width: "32%" }}>
                      Typical effort, in places
                    </th>
                    <th scope="col" style={{ width: "32%" }}>
                      Effort left after support
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {known.map((r) => (
                    <tr key={r.group}>
                      <th scope="row">{groupName(r.group)}</th>
                      <td>{r.with_plan}</td>
                      <td>{bar(r.effort, "")}</td>
                      <td>{bar(r.effort_left, "pale")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="takeaways">
              <div>
                <strong>What support takes off</strong>
                <p>
                  The two columns side by side show how much of the climb the school can carry before
                  it asks the student.
                </p>
              </div>
              <div>
                <strong>Students with no plan</strong>
                <p>
                  {alone === 0
                    ? "Every flagged student has a realistic plan."
                    : `${plural(alone, "student has", "students have")} no realistic plan. ${list(
                        known.filter((r) => r.no_plan > 0).map((r) => `${groupName(r.group)}: ${r.no_plan}`),
                      )}.`}
                </p>
              </div>
            </div>
            <Notice>
              Typical means the middle of the group: half need more, half need less. Both columns count
              the same students.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

const VERDICT = { ok: "About the same", watch: "Something changed, look closer", retrain: "Worse, look closer" };
const SMALL = 30; // students a class needs before a comparison means anything

function Classes({ model }: { model: string }) {
  const checks = useApi<Check[]>(`/monitoring?model=${model}`);
  return (
    <Wait on={checks} what="the checks">
      {(all) => {
        const rows = [...all].reverse();
        const compared = rows.filter((r) => r.n >= SMALL);
        const worse = compared.filter((r) => r.verdict === "retrain").length;
        const changed = compared.filter((r) => r.verdict === "watch").length;
        const share = (r: Check, harm: "missed" | "needless", look: string) => {
          const v = r.outcomes?.[harm];
          return v === undefined ? (
            r.outcomes ? (
              "Too few to tell"
            ) : (
              "Not known yet"
            )
          ) : (
            <Bar share={v} look={look}>
              {percent(v)}
            </Bar>
          );
        };
        return (
          <main className="sheet" tabIndex={-1}>
            <div className="stack" style={{ maxWidth: 900 }}>
              <h1>
                {!rows.length
                  ? "No new class has been checked yet."
                  : worse
                    ? `The model does not hold up in ${worse} of ${plural(compared.length, "class", "classes")}.`
                    : changed
                      ? `Something has changed in ${changed} of ${plural(compared.length, "class", "classes")}.`
                      : "The model holds up in the classes checked so far."}
              </h1>
              <p className="lead" style={{ fontSize: 17 }}>
                A model can be fair on the classes it learned from and unfair on the next one. This tab
                shows the check of each new class list.
              </p>
            </div>
            {rows.length > 0 && (
              <div className="scroll" tabIndex={0} role="region" aria-label="Classes">
                <table style={{ minWidth: 760 }}>
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">Students</th>
                      <th scope="col" style={{ width: "20%" }}>
                        Missed support
                      </th>
                      <th scope="col" style={{ width: "20%" }}>
                        Needless flag
                      </th>
                      <th scope="col">Compared with before</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={`${r.at} ${r.label}`}>
                        <th scope="row">
                          {r.label}
                          <small style={{ display: "block", fontWeight: 400 }}>{day(r.at)}</small>
                        </th>
                        <td>{r.n}</td>
                        <td>{share(r, "missed", "")}</td>
                        <td>{share(r, "needless", "stigma")}</td>
                        <td>
                          <strong>{r.n < SMALL ? "Too few to tell" : VERDICT[r.verdict]}</strong>
                          {r.n >= SMALL && r.findings.length > 0 && (
                            <details>
                              <summary>What changed</summary>
                              <ul>
                                {r.findings.map((f) => (
                                  <li key={f.text}>{f.text}</li>
                                ))}
                              </ul>
                            </details>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <section className="stack">
              <h2>When a class looks worse</h2>
              <p>
                Check the class list for missing records first. Then ask its advisors to lean on what
                they know until the model has been checked.
              </p>
            </section>
            <Notice>
              {rows.length
                ? "Missed support and needless flags are known only once the course has ended and the results are in, and need at least 20 students who struggled."
                : `The person who runs XAI-ED adds a class with: xai-ed monitor class.csv --model ${model} --label "Autumn 2026".`}
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

function Decisions({ model }: { model: string }) {
  const decisions = useApi<DecisionsByGroup>(`/decisions/groups?model=${model}`);
  return (
    <Wait on={decisions} what="the decisions">
      {(data) => {
        const most = Math.max(1, ...Object.values(data.reasons));
        const order = AXES.flatMap(([, , groups]) => groups);
        const groups = order.flatMap((g) => data.groups.find((r) => r.group === g) ?? []);
        return (
          <main className="sheet" tabIndex={-1}>
            <div className="stack" style={{ maxWidth: 900 }}>
              <h1>
                {data.decided === 0
                  ? "No decision has been recorded yet."
                  : `Advisors said No to ${data.said_no} of the ${plural(data.decided, "student")} the model suggested.`}
              </h1>
              <p className="lead" style={{ fontSize: 17 }}>
                Going against the model is a normal part of the job. The reasons show what the model
                does not know.
              </p>
            </div>
            <div className="columns">
              <section>
                <h2>Why advisors said No</h2>
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Reason</th>
                      <th scope="col" style={{ width: "45%" }}>
                        Times given
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {REASONS.map(([key, text]) => (
                      <tr key={key}>
                        <th scope="row" style={{ fontWeight: 500 }}>
                          {text}
                        </th>
                        <td>
                          <Bar share={data.reasons[key] ?? 0} of={most}>
                            {data.reasons[key] ?? 0}
                          </Bar>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
              <section>
                <h2>Does this happen more for one group?</h2>
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Group</th>
                      <th scope="col">Decided</th>
                      <th scope="col" style={{ width: "45%" }}>
                        Said No
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {groups.map((g) => (
                      <tr key={g.group}>
                        <th scope="row">{groupName(g.group)}</th>
                        <td>{g.decided ?? `Under ${data.min_decisions}`}</td>
                        <td>
                          {g.said_no === null ? (
                            "Too few to show"
                          ) : (
                            <Bar share={g.said_no}>{percent(g.said_no)}</Bar>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            </div>
            <Notice>
              This tab counts decisions by group. It does not name or rank advisors. A group with fewer
              than {data.min_decisions} decisions is not shown, because it could point to a person.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

export function NotRun({ what, command }: { what: string; command: string }) {
  return (
    <main className="sheet" tabIndex={-1}>
      <State icon="empty" title="Nothing to show yet" page>
        <p>
          There are no results for {what}. The person who runs XAI-ED can make them with: xai-ed{" "}
          {command}.
        </p>
      </State>
    </main>
  );
}
