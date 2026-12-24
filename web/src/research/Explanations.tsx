import { type FormEvent, useState } from "react";
import { call, useApi, useSend } from "../api";
import type { AdviceQuality, Checks, Feature, Metrics, Model, Quality, Student } from "../types";
import { Button, Notice, State, Wait } from "../ui";
import { NAMES, percent } from "../words";
import { Card, Export, Ranged, Table } from "./Research";

type Group = "faithfulness" | "stability";
const CHECKS: [Group, string, string, string][] = [
  ["faithfulness", "deletion", "Taking away the top reasons changes the estimate", "The reasons are not what drives the estimate."],
  ["stability", "same_main_reason", "Same main reason when the model is trained again", "The main reason is uncertain. The app says so."],
  ["stability", "top_k_jaccard", "Same top three when the model is trained again", "Treat the order of the reasons as a guess."],
  ["stability", "sign_agreement", "Same direction when the model is trained again", "A reason may count for or against."],
  ["stability", "nudged_top_k_jaccard", "Same top three when the record changes slightly", "Small errors in a record change the story."],
];
const TRUTH: [string, string, string][] = [
  ["right_direction", "Main reasons that point the right way", "higher"],
  ["top_k_precision", "Top three that are truly in the top three", "higher"],
  ["rank_correlation", "Order of the reasons, against the true order", "higher"],
  ["wrong_reason", "Main reason that is no reason at all", "lower"],
];
const DATA: Record<string, string> = {
  synthetic: "Simulated course",
  oulad: "Open University (real)",
  uci_student: "Portuguese schools (real)",
};
const PLANS: [string, string][] = [
  ["greedy", "Step by step"],
  ["least", "Least effort"],
  ["knock_on", "Least effort, with knock-on effects"],
  ["robust", "The same, and other models agree"],
];

export function Explanations({ model }: { model: Model }) {
  const checks = useApi<Checks>("/explanation-checks");
  return (
    <Wait on={checks} what="the checks">
      {(data) => {
        const sets = Object.entries(data.datasets).flatMap(([key, d]) => {
          const own = d.models[model.name];
          return own ? [{ key, own }] : [];
        });
        return (
          <main className="sheet dense" tabIndex={-1}>
            <div className="between">
              <h1>Can the explanations be trusted?</h1>
              <Export
                name={`explanation-checks-${model.name}`}
                rows={() =>
                  CHECKS.map(([group, key]) => ({
                    check: key,
                    ...Object.fromEntries(
                      sets.map((s) => [s.key, s.own[group].metrics[key] ?? null]),
                    ),
                  }))
                }
              />
            </div>
            <div className="cards">
              <Card title={`Checks that need no known truth: ${model.label}`} wide>
                {sets.length > 0 ? (
                  <Table
                    label="Checks"
                    head={["Check", ...sets.map((s) => DATA[s.key] ?? s.key), "What a low score means"]}
                  >
                    {CHECKS.map(([group, key, text, low]) => (
                      <tr key={key}>
                        <th scope="row">{text}</th>
                        {sets.map((s) => (
                          <td key={s.key}>
                            <Ranged
                              value={s.own[group].metrics[key]}
                              range={s.own[group].confidence_intervals[key]}
                            />
                          </td>
                        ))}
                        <td>{low}</td>
                      </tr>
                    ))}
                  </Table>
                ) : (
                  <p>This model has not been checked.</p>
                )}
                <p className="muted">
                  From 0 to 1; higher is better. The first row compares with the best order there is.
                </p>
              </Card>
              <Truth model={model} />
              <Plans model={model} />
              <Compare model={model} />
              <CannotTell model={model} />
            </div>
            <Notice>
              A reason tells what the model used, not what caused the student's trouble. Only the
              simulated course knows its true reasons, so only there can they be marked right or
              wrong.
            </Notice>
          </main>
        );
      }}
    </Wait>
  );
}

function Truth({ model }: { model: Model }) {
  const quality = useApi<Quality>("/explanation-quality");
  return (
    <Card title="Two methods against the simulator's truth">
      <Wait on={quality} what="the comparison">
        {(data) => {
          const own = data.models[model.name]?.methods;
          if (!own) return <p>This model has not been compared.</p>;
          const names = Object.keys(own.scores);
          return (
            <Table label="Methods" head={["Check", ...names.map((n) => n.toUpperCase()), "Better"]}>
              {TRUTH.map(([key, text, better]) => (
                <tr key={key}>
                  <th scope="row">{text}</th>
                  {names.map((n) => (
                    <td key={n}>
                      <Ranged
                        value={own.scores[n]?.metrics[key]}
                        range={own.scores[n]?.confidence_intervals[key]}
                      />
                    </td>
                  ))}
                  <td>{better}</td>
                </tr>
              ))}
            </Table>
          );
        }}
      </Wait>
    </Card>
  );
}

function Plans({ model }: { model: Model }) {
  const advice = useApi<AdviceQuality>("/advice-quality");
  return (
    <Card title="Plans: can students follow them?">
      <Wait on={advice} what="the plans">
        {(data) => {
          const own = data.models[model.name]?.methods;
          if (!own) return <p>This model's plans have not been checked.</p>;
          return (
            <Table
              label="Plans"
              head={["How the plan is made", "Found", "Holds for other models", "Followed before", "Effort, in places"]}
            >
              {PLANS.map(([key, name]) => {
                const m = own[key];
                const cell = (what: string, text = (v: number) => percent(v)) => (
                  <td>
                    <Ranged value={m?.[what]?.mean} range={m?.[what]?.interval} text={text} />
                  </td>
                );
                return (
                  m && (
                    <tr key={key}>
                      <th scope="row">{name}</th>
                      {cell("found")}
                      {cell("holds_for_others")}
                      {cell("plausible")}
                      {cell("effort", (v) => v.toFixed(0))}
                    </tr>
                  )
                );
              })}
            </Table>
          );
        }}
      </Wait>
      <p className="muted">
        Every plan asks only for things a student can change. "Followed before" means that enough
        earlier students like this one have been where the plan leads.
      </p>
    </Card>
  );
}

/** SHAP and LIME for one student, asked for by number because LIME takes a moment. */
function Compare({ model }: { model: Model }) {
  const [id, setId] = useState("");
  const [answer, setAnswer] = useState<{
    id: string;
    rows: { feature: Feature; shap: number; lime: number; same: boolean }[];
  } | null>(null);
  const [message, setMessage] = useState("");
  const work = useSend();
  function submit(e: FormEvent) {
    e.preventDefault();
    const who = id.trim().toUpperCase();
    if (!who) return setMessage("Enter a student number first.");
    setMessage("");
    void work.send(async () => {
      const student = await call<Student>(`/students/${encodeURIComponent(who)}?model=${model.name}`);
      const lime = await call<{ lime_weights: Record<Feature, number> }>("/explain/lime", {
        json: {
          model: model.name,
          features: Object.fromEntries(student.record.map((r) => [r.feature, r.value])),
        },
      });
      const rank = (weights: [Feature, number][]) =>
        new Map(
          [...weights]
            .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
            .map(([f], i) => [f, i + 1] as const),
        );
      const shap = rank(student.reasons.map((r) => [r.feature, r.effect]));
      const other = rank(Object.entries(lime.lime_weights) as [Feature, number][]);
      const rows = student.reasons
        .map((r) => ({
          feature: r.feature,
          shap: shap.get(r.feature) ?? 0,
          lime: other.get(r.feature) ?? 0,
          same: r.effect < 0 === (lime.lime_weights[r.feature] ?? 0) < 0,
        }))
        .sort((a, b) => a.shap - b.shap);
      setAnswer({ id: who, rows });
    });
  }
  const shared = answer?.rows.filter((r) => r.shap <= 3 && r.lime <= 3).length ?? 0;
  return (
    <Card title={answer ? `${answer.id}: do the methods agree?` : "One student: do the methods agree?"}>
      <form className="row" style={{ alignItems: "flex-end" }} onSubmit={submit}>
        <label className="field small">
          Student
          <input value={id} placeholder="S00000" onChange={(e) => setId(e.target.value)} />
        </label>
        <Button type="submit" kind="second" busy={work.busy && "Comparing…"}>
          Compare
        </Button>
      </form>
      <p role="status" className={work.error || message ? "problem" : ""}>
        {work.error ??
          (message || (answer && `They share ${shared} of their top three reasons.`))}
      </p>
      {answer && (
        <Table label="Ranks" head={["Reason", "Place in SHAP", "Place in LIME", "Same direction"]}>
          {answer.rows.map((r) => (
            <tr key={r.feature}>
              <th scope="row">{NAMES[r.feature]}</th>
              <td>{r.shap}</td>
              <td>{r.lime}</td>
              <td>{r.same ? "Yes" : "No"}</td>
            </tr>
          ))}
        </Table>
      )}
    </Card>
  );
}

function CannotTell({ model }: { model: Model }) {
  const metrics = useApi<Metrics>("/models/metrics");
  return (
    <Card title="Where the model cannot tell">
      <Wait on={metrics} what="the numbers">
        {(data) => {
          const own = data.conformal[model.name];
          if (!own)
            return (
              <State icon="empty" title="Not worked out for this model" inline>
                <p>Run xai-ed evaluate to add it.</p>
              </State>
            );
          const row = (key: string, text: string) => (
            <tr>
              <th scope="row">{text}</th>
              <td>
                <Ranged
                  value={own.metrics[key]}
                  range={own.confidence_intervals[key]}
                  text={(v) => percent(v)}
                />
              </td>
            </tr>
          );
          return (
            <Table label="Where the model cannot tell" head={["What happens", "Test students"]}>
              {row("refer_rate", "Too close to call, so a person decides alone")}
              {row("decided_accuracy", "Right when it does decide")}
              {row("coverage", `The truth is among the answers it leaves open (promise: ${percent(own.rule?.level ?? 0.9)})`)}
            </Table>
          );
        }}
      </Wait>
    </Card>
  );
}
