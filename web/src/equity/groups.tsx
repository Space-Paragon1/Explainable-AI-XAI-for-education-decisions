import type { Equity, Fix, Gap, GroupHarm, Harm } from "../types";
import { Bar, Scroll } from "../ui";
import { groupName, list, percent } from "../words";

// Shared by the equity officer's pages and the researcher's fairness page.

export const AXES: [axis: string, name: string, groups: string[]][] = [
  ["ses_index", "By family background (SES, socioeconomic status)", ["High SES", "Middle SES", "Low SES"]],
  ["first_gen", "By generation in college", ["First-gen", "Continuing"]],
];
const HARMS: Harm[] = ["missed_support", "stigma"];
const CLEAR = 0.1; // a gap this unlikely under chance is named in the headline

type ModelEquity = Equity["models"][string];

export function HarmKey() {
  return (
    <div className="key">
      <span>
        <span className="bar">
          <span />
        </span>
        <span>
          <strong>Missed support:</strong> at risk but not flagged
        </span>
      </span>
      <span>
        <span className="bar">
          <span className="stigma" />
        </span>
        <span>
          <strong>Needless flag:</strong> on track but flagged
        </span>
      </span>
    </div>
  );
}

export function HarmTable({
  name,
  groups,
  order,
  longest,
}: {
  name: string;
  groups: Record<string, GroupHarm>;
  order: string[];
  longest: number;
}) {
  const cell = (v: number | null, look: string) =>
    v === null ? (
      "Too few to tell"
    ) : (
      <Bar share={v} of={longest} look={look}>
        {percent(v)}
      </Bar>
    );
  return (
    <Scroll label={`Harm ${name.charAt(0).toLowerCase()}${name.slice(1)}`}>
      <table style={{ minWidth: 560 }}>
        <thead>
          <tr>
            <th scope="col" style={{ width: "22%" }}>
              Group
            </th>
            <th scope="col" style={{ width: "12%" }}>
              Students
            </th>
            <th scope="col">Missed support</th>
            <th scope="col">Needless flag</th>
          </tr>
        </thead>
        <tbody>
          {order.map((group) => {
            const g = groups[group];
            return (
              g && (
                <tr key={group}>
                  <th scope="row">{groupName(group)}</th>
                  <td>{g.n}</td>
                  <td>{cell(g.missed_support, "")}</td>
                  <td>{cell(g.stigma, "stigma")}</td>
                </tr>
              )
            );
          })}
        </tbody>
      </table>
    </Scroll>
  );
}

export function longestBar(model: ModelEquity): number {
  return Math.max(
    0.01,
    ...AXES.flatMap(([axis]) =>
      Object.values(model.axes[axis]?.groups ?? {}).flatMap((g) => HARMS.map((h) => g[h] ?? 0)),
    ),
  );
}

/** The groups a harm clearly falls on, one per way of grouping. */
function hardest(model: ModelEquity, harm: Harm): string[] {
  return AXES.flatMap(([axis]) => {
    const gap = model.axes[axis]?.gaps[harm];
    return gap && gap.p_value < CLEAR ? [groupName(gap.worst)] : [];
  });
}
export function headline(model: ModelEquity): string {
  const missed = hardest(model, "missed_support");
  const needless = hardest(model, "stigma");
  if (!missed.length && !needless.length)
    return "No group is clearly harmed more than another in this class.";
  const say = (groups: string[], what: string) => {
    const [first = "", ...rest] = groups;
    // "Low SES and first-generation students"
    const names = list([first, ...rest.map((g) => g.charAt(0).toLowerCase() + g.slice(1))]);
    return groups.length ? `${names} students are ${what}.` : "";
  };
  return [say(missed, "missed most"), say(needless, "flagged most without need")]
    .filter(Boolean)
    .join(" ");
}

const about = (n: number) => `${Math.round(100 * n)}`;
export function gapText(gap: Gap | null | undefined): string {
  if (!gap) return "too few students to tell";
  return `${about(gap.gap)} ${about(gap.gap) === "1" ? "point" : "points"} (likely between ${about(gap.interval[0])} and ${about(gap.interval[1])}; chance alone gives about ${about(gap.by_chance)})`;
}

/**
 * One row per kind of fix: the setting that narrows the gap most without waste. Doing nothing is
 * always there, even when some fix beats it at everything: the others are compared with it.
 */
export function bestFixes(all: Fix[]): Fix[] {
  const best = new Map<string, Fix>();
  for (const f of all) {
    const now = best.get(f.method);
    if ((f.on_front || f.method === "none") && (!now || f.gap_ses_index.mean < now.gap_ses_index.mean)) best.set(f.method, f);
  }
  return [...best.values()].sort((a, b) => b.gap_ses_index.mean - a.gap_ses_index.mean);
}
export function fixName(f: Fix): string {
  if (f.method === "none") return "Do nothing";
  if (f.method === "reweighing") return f.strength > 1 ? "Strong reweighing" : "Reweighing";
  if (f.method === "constrained") return "Constrained training";
  const whose = f.method === "thresholds_both" ? "A threshold per SES and generation" : "A threshold per group";
  return f.strength < 1 ? `${whose}, half way` : whose;
}
