import { useApi } from "../api";
import { Scatter } from "../charts";
import { NotRun } from "../equity/Equity";
import { AXES, HarmKey, HarmTable, bestFixes, fixName, longestBar } from "../equity/groups";
import type { Equity, Model } from "../types";
import { Notice, Wait } from "../ui";
import { percent, points } from "../words";
import { Card, Export, Ranged, Table } from "./Research";
import { signed } from "./Students";

export function Fairness({ model, models }: { model: Model; models: Model[] }) {
  const equity = useApi<Equity>("/equity");
  return (
    <Wait on={equity} what="the equity check">
      {(data) => {
        const own = data.models[model.name];
        const courses = data.mitigation.courses;
        const tested = model.name in courses ? model.name : (Object.keys(courses)[0] ?? "");
        const label = models.find((m) => m.name === tested)?.label ?? tested;
        const fixes = bestFixes(courses[tested] ?? []);
        const none = fixes.find((f) => f.method === "none");
        if (!own) return <NotRun what={`the ${model.label} model`} command="equity" />;
        return (
          <main className="sheet dense" tabIndex={-1}>
            <div className="between">
              <h1>Which groups does each model fail, and what does a fix cost?</h1>
              <Export
                name={`harm-by-group-${model.name}`}
                rows={() =>
                  AXES.flatMap(([axis]) =>
                    Object.entries(own.axes[axis]?.groups ?? {}).map(([group, g]) => ({
                      axis,
                      group,
                      n: g.n,
                      missed_support: g.missed_support,
                      needless_flag: g.stigma,
                    })),
                  )
                }
              />
            </div>
            <div className="cards">
              <Card title={`Two harms by group: ${model.label}, ${data.evaluation.n_audit} students`} wide>
                <HarmKey />
                {AXES.map(([axis, name, order]) => (
                  <HarmTable
                    key={axis}
                    name={name}
                    groups={own.axes[axis]?.groups ?? {}}
                    order={order}
                    longest={longestBar(own)}
                  />
                ))}
                <Table
                  label="Gaps"
                  head={["Widest gap, in points", "Missed support", "By chance", "Needless flag", "By chance"]}
                >
                  {AXES.map(([axis, name]) => {
                    const { missed_support: missed, stigma } = own.axes[axis]?.gaps ?? {};
                    return (
                      <tr key={axis}>
                        <th scope="row">{name}</th>
                        {[missed, stigma].flatMap((g, i) => [
                          <td key={`${i} gap`}>
                            {g ? <Ranged value={g.gap} range={g.interval} text={points} /> : "Too few"}
                          </td>,
                          <td key={`${i} chance`}>
                            {g ? (
                              <>
                                {points(g.by_chance)}
                                <small>
                                  {g.p_value < 0.001 ? "p < 0.001" : `p = ${g.p_value.toFixed(3)}`}
                                </small>
                              </>
                            ) : (
                              ""
                            )}
                          </td>,
                        ])}
                      </tr>
                    );
                  })}
                </Table>
              </Card>
              {none && (
                <>
                  <Card title={`What a fix costs: ${label}, in points`}>
                    <Table label="Fixes" head={["Fix", "SES gap", "Change", "Average harm", "Change"]}>
                      {fixes.map((f) => (
                        <tr key={f.method}>
                          <th scope="row">{fixName(f)}</th>
                          <td>
                            <Ranged value={f.gap_ses_index.mean} range={f.gap_ses_index.interval} text={points} />
                          </td>
                          <td>
                            {f !== none && signed(100 * (f.gap_ses_index.mean - none.gap_ses_index.mean), 1)}
                          </td>
                          <td>
                            <Ranged value={f.mean_harm.mean} range={f.mean_harm.interval} text={points} />
                          </td>
                          <td>{f !== none && signed(100 * (f.mean_harm.mean - none.mean_harm.mean), 1)}</td>
                        </tr>
                      ))}
                    </Table>
                  </Card>
                  <Card title="Gap against average harm">
                    <Scatter
                      title="Gap between SES groups against average harm for each fix. The values are in the table beside it."
                      xName="Gap between SES groups, in points"
                      yName="Average harm, in points"
                      spots={fixes.map((f) => ({
                        name: fixName(f),
                        x: 100 * f.gap_ses_index.mean,
                        y: 100 * f.mean_harm.mean,
                        xAt: [100 * f.gap_ses_index.interval[0], 100 * f.gap_ses_index.interval[1]],
                        yAt: [100 * f.mean_harm.interval[0], 100 * f.mean_harm.interval[1]],
                      }))}
                    />
                  </Card>
                </>
              )}
            </div>
            <Notice>
              {tested !== model.name && `The fixes were tested with ${label}, not ${model.label}. `}
              Lower and further left is better on the chart. The thin lines are{" "}
              {percent(0.95)} ranges over simulated courses.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}
