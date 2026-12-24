import { useApi } from "../api";
import { LineChart } from "../charts";
import type { Curves, Metrics, Model } from "../types";
import { Notice, Wait } from "../ui";
import { percent } from "../words";
import { Card, Export, Ranged, Table } from "./Research";

const TENTHS = [0, 0.2, 0.4, 0.6, 0.8, 1];
const share = (v: number) => percent(v);
/** 1 minus a share, whose range turns over too. */
const rest = (v: number | undefined) => (v === undefined ? undefined : 1 - v);
const turned = (r: [number, number] | undefined): [number, number] | undefined =>
  r && [1 - r[1], 1 - r[0]];

export function Models({ model, models }: { model: Model; models: Model[] }) {
  const metrics = useApi<Metrics>("/models/metrics");
  const curves = useApi<Curves>(`/models/${model.name}/curves`);
  return (
    <Wait on={metrics} what="the metrics">
      {(data) => {
        const row = (m: Model) => ({
          m,
          at: data.metrics[m.name] ?? {},
          range: data.confidence_intervals[m.name] ?? {},
        });
        const rows = models
          .map(row)
          .sort((a, b) => (b.at.roc_auc ?? 0) - (a.at.roc_auc ?? 0));
        const best = rows[0];
        const same = rows.filter(
          (r) => (r.range.roc_auc?.[1] ?? 0) >= (best?.range.roc_auc?.[0] ?? Number.POSITIVE_INFINITY),
        );
        return (
          <main className="sheet dense" tabIndex={-1}>
            <div className="between">
              <div className="stack" style={{ gap: 6 }}>
                <h1>Which model is better?</h1>
                {rows.length > 1 && same.length === rows.length && (
                  <p className="lead" style={{ fontSize: 17 }}>
                    The ranges overlap, so these students do not settle it. A model that can be read
                    by itself costs little here.
                  </p>
                )}
              </div>
              <Export
                name="models"
                rows={() =>
                  rows.map(({ m, at }) => ({
                    model: m.name,
                    readable_by_itself: m.glass_box ? "yes" : "no",
                    auc: at.roc_auc ?? null,
                    accuracy: at.accuracy ?? null,
                    calibration_error: at.ece ?? null,
                    missed_support: rest(at.at_risk_recall) ?? null,
                    needless_flag: rest(at.recall) ?? null,
                  }))
                }
              />
            </div>
            <div className="cards">
              <Card title="Side by side, on students held back from training" wide>
                <Table
                  label="Models"
                  head={[
                    "Model",
                    "AUC",
                    "Accuracy",
                    "Calibration error",
                    "Missed support",
                    "Needless flag",
                    "Readable by itself",
                  ]}
                >
                  {rows.map(({ m, at, range }) => (
                    <tr key={m.name} className={m.name === model.name ? "chosen" : ""}>
                      <th scope="row">{m.label}</th>
                      <td>
                        <Ranged value={at.roc_auc} range={range.roc_auc} />
                      </td>
                      <td>
                        <Ranged value={at.accuracy} range={range.accuracy} />
                      </td>
                      <td>
                        <Ranged value={at.ece} range={undefined} />
                      </td>
                      <td>
                        <Ranged
                          value={rest(at.at_risk_recall)}
                          range={turned(range.at_risk_recall)}
                          text={share}
                        />
                      </td>
                      <td>
                        <Ranged value={rest(at.recall)} range={turned(range.recall)} text={share} />
                      </td>
                      <td>{m.glass_box ? "Yes" : "No"}</td>
                    </tr>
                  ))}
                </Table>
              </Card>
              <Wait on={curves} what="the charts">
                {(c) => <Charts curves={c} model={model} />}
              </Wait>
            </div>
            <Notice>
              Below each value is its {percent(data.evaluation.ci_level ?? 0.95)} range, from drawing
              the test students again and again. When two ranges overlap, these students do not show
              that one model is better. The calibration error has no range: drawing again always makes
              it look worse.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

function Charts({ curves, model }: { curves: Curves; model: Model }) {
  const unit = { yRange: [0, 1] as [number, number], yTicks: TENTHS, yText: share, xText: share };
  const { threshold } = curves.in_use;
  return (
    <>
      <Card title="Is a 70% chance really 70%? (calibration)">
        <LineChart
          {...unit}
          title={`Calibration of ${model.label}: the stated chance of mastery against the share that reached it`}
          lines={[
            {
              name: model.label,
              look: "own",
              points: curves.calibration.map((p) => [p.said, p.happened]),
            },
          ]}
          dots
          diagonal="exactly right"
          xName="Chance the model gave"
          yName="Share that reached mastery"
          xRange={[0, 1]}
          xTicks={TENTHS}
        />
      </Card>
      <Card title="Correct flags against needless flags (ROC)">
        <LineChart
          {...unit}
          title={`ROC of ${model.label}: students flagged who needed it against students flagged who did not`}
          lines={[
            { name: model.label, look: "own", points: curves.roc.map((p) => [p.needless, p.caught]) },
          ]}
          diagonal="guessing"
          xName="Flagged without need"
          yName="Flagged and in need"
          xRange={[0, 1]}
          xTicks={TENTHS}
        />
      </Card>
      <Card title="What the threshold does" wide>
        <LineChart
          {...unit}
          title="Missed support and needless flags at every threshold"
          lines={[
            {
              name: "Missed support",
              look: "own",
              points: curves.sweep.map((p) => [p.threshold, p.missed_support]),
            },
            {
              name: "Needless flag",
              look: "stigma",
              points: curves.sweep.map((p) => [p.threshold, p.needless_flag]),
            },
          ]}
          mark={{ x: threshold, name: `In use: ${threshold.toFixed(2)}` }}
          xName="Threshold on P(mastery)"
          yName="Share of students"
          xRange={[0, 1]}
          xTicks={TENTHS}
          xText={(v) => v.toFixed(2)}
        />
        <p className="muted">
          The threshold in use is {threshold.toFixed(2)}. A student whose P(mastery) is lower is
          suggested for support. At this threshold {percent(curves.in_use.missed_support)} of the
          students in need are missed and {percent(curves.in_use.needless_flag)} of the others are
          flagged ({curves.n} test students).
        </p>
      </Card>
    </>
  );
}
