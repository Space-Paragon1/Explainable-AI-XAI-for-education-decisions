import { useApi } from "../api";
import type { Curves, Equity, Manifest, Metrics, Model } from "../types";
import { useSession } from "../ui";
import { day, percent } from "../words";
import { Card } from "./Research";

export function About({ model }: { model: Model }) {
  const { me } = useSession();
  const curves = useApi<Curves>(`/models/${model.name}/curves`);
  const equity = useApi<Equity>("/equity");
  const metrics = useApi<Metrics>("/models/metrics");
  const manifest = useApi<Manifest>(`/models/${model.name}/manifest`);
  const threshold = curves.data?.in_use.threshold.toFixed(2);
  const rule = metrics.data?.conformal[model.name]?.rule;
  const learned = rule ? rule.n_at_risk + rule.n_on_track : null;
  const sizes = [
    learned && `${learned.toLocaleString("en")} to learn from`,
    curves.data && `${curves.data.n} to test the model`,
    equity.data && `${equity.data.evaluation.n_audit} for the equity check`,
  ].filter(Boolean);
  return (
    <main className="sheet dense" tabIndex={-1}>
      <h1>What this is, and what it is not</h1>
      <div className="cards">
        <Card title="Use">
          <dl className="words">
            <dt>Meant for</dt>
            <dd>Helping staff choose whom to see first and what to offer.</dd>
            <dt>Not meant for</dt>
            <dd>Grading, admission, discipline or any decision without a person.</dd>
            <dt>Who decides</dt>
            <dd>A person, every time. The model only suggests.</dd>
            <dt>The students</dt>
            <dd>
              {me.simulated
                ? "Simulated. No real person is in the data."
                : "Real. Treat everything here as private."}
            </dd>
          </dl>
        </Card>
        <Card title="Data">
          <dl className="words">
            <dt>Source</dt>
            <dd>
              {me.simulated
                ? "A simulator with written rules: each value follows from its causes plus chance. Its sizes are plausible choices, not measurements of real students."
                : "Your school's own records."}
            </dd>
            <dt>Size</dt>
            <dd>{sizes.length ? `Students: ${sizes.join(", ")}.` : "Not known yet."}</dd>
            <dt>Known gaps</dt>
            <dd>
              Nothing about race, disability, language or life outside the course. Group membership is
              used only to check fairness, never to make an estimate.
            </dd>
          </dl>
        </Card>
        <Card title="Plain words and model words">
          <dl className="words">
            <dt>Suggested for support</dt>
            <dd>P(mastery) is below the threshold{threshold && ` of ${threshold}`}.</dd>
            <dt>Very likely to miss mastery</dt>
            <dd>P(mastery) of 0.10 or less.</dd>
            <dt>Likely to</dt>
            <dd>Up to 0.30.</dd>
            <dt>More likely than not to</dt>
            <dd>Up to 0.50.</dd>
            <dt>May miss mastery</dt>
            <dd>Above 0.50, but still below the threshold.</dd>
            <dt>The model cannot tell</dt>
            <dd>
              Both answers stay possible at the {percent(rule?.level ?? 0.9)} level (conformal
              prediction).
            </dd>
            <dt>Effort</dt>
            <dd>Places in the class the student would climb, summed over the changes.</dd>
            <dt>Missed support</dt>
            <dd>At risk but not flagged.</dd>
            <dt>Needless flag</dt>
            <dd>On track but flagged.</dd>
          </dl>
        </Card>
        <Card title="Versions">
          <dl className="words">
            <dt>Model shown</dt>
            <dd>
              {model.label}
              {manifest.data && `, trained on ${day(manifest.data.created_at)}`}
            </dd>
            <dt>Model in use</dt>
            <dd>{me.models?.find((m) => m.name === me.live_model)?.label ?? me.live_model}</dd>
            {manifest.data && (
              <>
                <dt>Data</dt>
                <dd>
                  <code>{manifest.data.data_sha256.slice(0, 12)}</code> (first digits of its SHA-256)
                </dd>
              </>
            )}
            {manifest.data?.model_sha256 && (
              <>
                <dt>Model file</dt>
                <dd>
                  <code>{manifest.data.model_sha256.slice(0, 12)}</code>
                </dd>
              </>
            )}
            <dt>Contact</dt>
            <dd>The person who runs XAI-ED at your school.</dd>
          </dl>
        </Card>
      </div>
    </main>
  );
}
