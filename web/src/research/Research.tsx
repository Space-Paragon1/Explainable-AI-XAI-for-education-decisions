import { type ReactNode, useState } from "react";
import { type Frame, Top } from "../App";
import { saveAs } from "../api";
import { to } from "../route";
import type { Model } from "../types";
import { Button, Tabs, useSession, useTitle } from "../ui";
import { About } from "./About";
import { Explanations } from "./Explanations";
import { Fairness } from "./Fairness";
import { Models } from "./Models";
import { Students } from "./Students";

const TABS = [
  ["students", "Students"],
  ["model", "Models"],
  ["fairness", "Fairness"],
  ["explanations", "Explanations"],
  ["about", "About"],
] as const;

export default function Research({ rest, tools }: Frame) {
  const { me } = useSession();
  const models = me.models ?? [];
  const [chosen, setChosen] = useState(me.live_model);
  const model: Model = models.find((m) => m.name === chosen) ??
    models[0] ?? { name: chosen, label: chosen, glass_box: false };
  const [tab, name] = TABS.find(([key]) => key === rest[0]) ?? TABS[0];
  useTitle(name);
  return (
    <div className="app dense">
      <Top nav={[["Research", "research", "students"]]} at="research">
        <label className="row">
          Model
          <select
            className="select"
            style={{ width: "auto" }}
            value={model.name}
            onChange={(e) => setChosen(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.name} value={m.name}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        {tools}
      </Top>
      <Tabs items={TABS.map(([key, text]) => [text, to("research", key)])} at={to("research", tab)} />
      {tab === "students" && <Students key={model.name} model={model} chosen={rest[1]} />}
      {tab === "model" && <Models model={model} models={models} />}
      {tab === "fairness" && <Fairness model={model} models={models} />}
      {tab === "explanations" && <Explanations key={model.name} model={model} />}
      {tab === "about" && <About model={model} />}
    </div>
  );
}

type Cell = string | number | boolean | null;
/** The page's main table with every digit, for a spreadsheet. */
export function Export({ name, rows }: { name: string; rows: () => Record<string, Cell>[] }) {
  return (
    <Button
      kind="quiet"
      icon="save"
      onClick={() => saveAs(new Blob([toCsv(rows())], { type: "text/csv" }), `${name}.csv`)}
    >
      Export (CSV)
    </Button>
  );
}
export function toCsv(rows: Record<string, Cell>[]): string {
  const cell = (v: Cell) => {
    const text = v === null ? "" : String(v);
    return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  const head = Object.keys(rows[0] ?? {});
  return [head, ...rows.map((r) => head.map((h) => r[h] ?? null))]
    .map((line) => line.map(cell).join(","))
    .join("\n");
}

export function Card({
  title,
  wide,
  children,
}: {
  title: string;
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <section className={wide ? "card full-width" : "card"}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

/** A table that scrolls sideways on its own when the window is narrow. */
export function Table({
  label,
  head,
  children,
}: {
  label: string;
  head: ReactNode[];
  children: ReactNode;
}) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={label}>
      <table>
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

/** "0.79" with "0.75 to 0.84" below it. */
export function Ranged({
  value,
  range,
  text = (v) => v.toFixed(2),
}: {
  value: number | undefined;
  range: [number, number] | undefined;
  text?: (v: number) => string;
}) {
  if (value === undefined || Number.isNaN(value)) return <>Not known</>;
  return (
    <>
      {text(value)}
      {range && (
        <small>
          {text(range[0])} to {text(range[1])}
        </small>
      )}
    </>
  );
}
