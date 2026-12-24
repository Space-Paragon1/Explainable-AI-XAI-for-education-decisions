import { useState } from "react";
import { LineChart, ticks } from "../charts";
import type { Feature, Student } from "../types";
import { percent } from "../words";

const CHOICES: [Feature, string, string][] = [
  ["study_time_min", "Study time", "Minutes a week"],
  ["avg_quiz_score", "Quiz results", "Result, out of 100"],
  ["attendance_rate", "Attendance", "Share attended"],
  ["practice_completion_rate", "Practice completed", "Share completed"],
];

export function Weeks({ weeks, name }: { weeks: Student["weeks"]; name: string }) {
  const [feature, setFeature] = useState<Feature>("study_time_min");
  const [, title, unit] = CHOICES.find(([f]) => f === feature) ?? CHOICES[0]!;
  const share = feature.endsWith("_rate");
  const all = weeks.flatMap((w) => [w.student[feature] ?? 0, w.typical[feature] ?? 0]);
  const marks = share ? [0, 0.25, 0.5, 0.75, 1] : ticks(feature === "avg_quiz_score" ? 100 : Math.max(60, ...all));
  return (
    <>
      <label className="row" style={{ fontWeight: 700 }}>
        Show
        <select
          className="select"
          style={{ width: "auto" }}
          value={feature}
          onChange={(e) => setFeature(e.target.value as Feature)}
        >
          {CHOICES.map(([f, text]) => (
            <option key={f} value={f}>
              {text}
            </option>
          ))}
        </select>
      </label>
      <LineChart
        title={`${title} of ${name} in each week, next to the middle of the class`}
        lines={[
          { name, look: "own", points: weeks.map((w) => [w.week, w.student[feature] ?? null]) },
          {
            name: "Middle of the class",
            look: "typical",
            points: weeks.map((w) => [w.week, w.typical[feature] ?? null]),
          },
        ]}
        dots
        xName="Week"
        yName={unit}
        xRange={[weeks[0]?.week ?? 1, Math.max(weeks.at(-1)?.week ?? 2, (weeks[0]?.week ?? 1) + 1)]}
        yRange={[0, marks.at(-1) ?? 1]}
        xTicks={weeks.map((w) => w.week)}
        yTicks={marks}
        xText={(v) => v.toFixed(0)}
        yText={(v) => (share ? percent(v) : v.toFixed(0))}
      />
    </>
  );
}
