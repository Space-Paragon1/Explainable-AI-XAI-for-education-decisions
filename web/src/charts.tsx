import { type PointerEvent, type ReactNode, useEffect, useId, useRef, useState } from "react";
import { Scroll } from "./ui";

// One chart for every line in the app: thin lines, one axis each way, names at the lines' ends
// or in a key above, a reading under the pointer and the same numbers as a table.

type Point = [x: number, y: number | null]; // null: not recorded, so the line has a gap
export interface Line {
  name: string;
  look: "own" | "typical" | "stigma";
  points: Point[];
}
interface Props {
  title: string; // read aloud in place of the drawing
  lines: Line[];
  xName: string;
  yName: string;
  xRange: [number, number];
  yRange: [number, number];
  xTicks: number[];
  yTicks: number[];
  xText: (v: number) => string;
  yText: (v: number) => string;
  dots?: boolean;
  diagonal?: string; // the name of the line from corner to corner
  mark?: { x: number; name: string };
  height?: number;
}

function useWidth() {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(560);
  useEffect(() => {
    if (!box.current || typeof ResizeObserver === "undefined") return;
    const watch = new ResizeObserver(([e]) => e && setWidth(Math.max(260, e.contentRect.width)));
    watch.observe(box.current);
    return () => watch.disconnect();
  }, []);
  return [box, width] as const;
}

export function LineChart(p: Props) {
  const [box, width] = useWidth();
  const [at, setAt] = useState<number | null>(null);
  const id = useId();
  const height = p.height ?? 260;
  const [left, right, top, bottom] = [52, 14, 28, 44];
  const x = (v: number) =>
    left + ((v - p.xRange[0]) / (p.xRange[1] - p.xRange[0])) * (width - left - right);
  const y = (v: number) =>
    height - bottom - ((v - p.yRange[0]) / (p.yRange[1] - p.yRange[0])) * (height - top - bottom);
  const path = (points: Point[]) =>
    points
      .map(([a, b], i) => {
        if (b === null) return "";
        const start = i === 0 || points[i - 1]?.[1] === null;
        return `${start ? "M" : "L"}${x(a).toFixed(1)} ${y(b).toFixed(1)}`;
      })
      .join("");
  const said = (v: number | null | undefined) => (v == null ? "Not recorded" : p.yText(v));
  const stops = p.lines[0]?.points ?? [];
  const near = (e: PointerEvent<SVGSVGElement>) => {
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    let best = 0;
    stops.forEach(([a], i) => {
      if (Math.abs(x(a) - px) < Math.abs(x(stops[best]?.[0] ?? 0) - px)) best = i;
    });
    setAt(stops.length ? best : null);
  };
  const here = at === null ? undefined : stops[at];
  return (
    <figure className="stack" style={{ margin: 0 }}>
      {p.lines.length > 1 && <Key lines={p.lines} />}
      <div className="chart" ref={box}>
        <svg
          role="img"
          aria-labelledby={id}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          onPointerMove={near}
          onPointerDown={near}
          onPointerLeave={() => setAt(null)}
        >
          <title id={id}>{p.title}</title>
          {p.yTicks.map((t) => (
            <g key={t}>
              <path className="grid" d={`M${left} ${y(t)}H${width - right}`} />
              <text x={left - 8} y={y(t) + 5} textAnchor="end">
                {p.yText(t)}
              </text>
            </g>
          ))}
          {p.xTicks.map((t) => (
            <text key={t} x={x(t)} y={height - bottom + 20} textAnchor="middle">
              {p.xText(t)}
            </text>
          ))}
          <path className="axis" d={`M${left} ${height - bottom}H${width - right}`} />
          <text x={left} y={14}>
            {p.yName}
          </text>
          <text x={(left + width - right) / 2} y={height - 4} textAnchor="middle">
            {p.xName}
          </text>
          {p.diagonal && (
            <>
              <path
                className="guide"
                d={`M${x(p.xRange[0])} ${y(p.yRange[0])}L${x(p.xRange[1])} ${y(p.yRange[1])}`}
              />
              <text x={x(p.xRange[1])} y={y(p.yRange[0]) - 10} textAnchor="end">
                Dashed: {p.diagonal}
              </text>
            </>
          )}
          {p.mark && (
            <>
              <path className="guide" d={`M${x(p.mark.x)} ${top}V${height - bottom}`} />
              <text className="name" x={x(p.mark.x) - 6} y={top + 10} textAnchor="end">
                {p.mark.name}
              </text>
            </>
          )}
          {p.lines.map((l) => (
            <g key={l.name}>
              {l.look === "stigma" && <path className="stigma-edge" d={path(l.points)} />}
              <path className={l.look} d={path(l.points)} />
              {p.dots &&
                l.look === "own" &&
                l.points.map(
                  ([a, b], i) =>
                    b !== null && (
                      <circle key={a} className="dot" cx={x(a)} cy={y(b)} r={i === at ? 7 : 5} />
                    ),
                )}
            </g>
          ))}
          {here && <path className="guide" d={`M${x(here[0])} ${top}V${height - bottom}`} />}
        </svg>
        {here && at !== null && (
          <div
            className="tip"
            style={x(here[0]) > width / 2 ? { right: width - x(here[0]) + 10 } : { left: x(here[0]) + 10 }}
          >
            <strong>
              {p.xName}: {p.xText(here[0])}
            </strong>
            {p.lines.map((l) => (
              <div key={l.name}>
                {p.lines.length > 1 ? l.name : p.yName}: {said(l.points[at]?.[1])}
              </div>
            ))}
          </div>
        )}
      </div>
      <Numbers
        head={[p.xName, ...(p.lines.length > 1 ? p.lines.map((l) => l.name) : [p.yName])]}
        rows={stops.map(([a], i) => [
          p.xText(a),
          ...p.lines.map((l) => said(l.points[i]?.[1])),
        ])}
      />
    </figure>
  );
}

function Key({ lines }: { lines: Line[] }) {
  return (
    <div className="key">
      {lines.map((l) => (
        <span key={l.name}>
          <span className="chart">
            <svg width="34" height="12" aria-hidden="true">
              {l.look === "stigma" && <path className="stigma-edge" d="M2 6H32" />}
              <path className={l.look} d="M2 6H32" />
            </svg>
          </span>
          {l.name}
        </span>
      ))}
    </div>
  );
}

export function Numbers({ head, rows }: { head: string[]; rows: ReactNode[][] }) {
  return (
    <details>
      <summary>Show these numbers as a table</summary>
      <Scroll label={head.join(", ")}>
        <table>
          <thead>
            <tr>
              {head.map((h) => (
                <th key={h} scope="col">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {r.map((c, j) => (j ? <td key={j}>{c}</td> : <th key={j} scope="row">{c}</th>))}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </details>
  );
}

/** About `n` round numbers from 0 to at least `max`. */
export function ticks(max: number, n = 4): number[] {
  const rough = max / n;
  const size = 10 ** Math.floor(Math.log10(rough || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * size).find((s) => s >= rough) ?? size;
  return Array.from({ length: Math.ceil(max / step - 1e-9) + 1 }, (_, i) => i * step);
}

export interface Spot {
  name: string;
  x: number;
  y: number;
  xAt: [number, number];
  yAt: [number, number];
}
/** Named points with their ranges as thin crosses. Axes start where the data does. */
export function Scatter({
  title,
  spots,
  xName,
  yName,
}: {
  title: string;
  spots: Spot[];
  xName: string;
  yName: string;
}) {
  const [box, width] = useWidth();
  const id = useId();
  const height = 300;
  const [left, right, top, bottom] = [44, 20, 28, 44];
  const span = (values: number[]): [number, number] => [
    Math.floor(Math.min(...values) / 5) * 5,
    Math.ceil(Math.max(...values) / 5) * 5,
  ];
  const xr = span(spots.flatMap((s) => s.xAt));
  const yr = span(spots.flatMap((s) => s.yAt));
  const x = (v: number) => left + ((v - xr[0]) / (xr[1] - xr[0])) * (width - left - right);
  const y = (v: number) => height - bottom - ((v - yr[0]) / (yr[1] - yr[0])) * (height - top - bottom);
  const steps = ([a, b]: [number, number]) =>
    Array.from({ length: Math.round((b - a) / 5) + 1 }, (_, i) => a + 5 * i);
  // Names beside their points, moved up until none covers another
  const labels: { left: number; right: number; at: number }[] = [];
  const placed = spots.map((s) => {
    const wide = 8 * s.name.length;
    const flip = x(s.x) + 12 + wide > width;
    const start = flip ? x(s.x) - 12 - wide : x(s.x) + 12;
    let at = y(s.y) - 10;
    while (labels.some((l) => start < l.right && l.left < start + wide && Math.abs(l.at - at) < 18))
      at -= 6;
    labels.push({ left: start, right: start + wide, at });
    return { ...s, flip, at };
  });
  return (
    <div className="chart" ref={box}>
      <svg role="img" aria-labelledby={id} height={height} viewBox={`0 0 ${width} ${height}`}>
        <title id={id}>{title}</title>
        {steps(yr).map((t) => (
          <g key={t}>
            <path className="grid" d={`M${left} ${y(t)}H${width - right}`} />
            <text x={left - 8} y={y(t) + 5} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {steps(xr).map((t) => (
          <text key={t} x={x(t)} y={height - bottom + 20} textAnchor="middle">
            {t}
          </text>
        ))}
        <path className="axis" d={`M${left} ${height - bottom}H${width - right}`} />
        <text x={left} y={14}>
          {yName}
        </text>
        <text x={(left + width - right) / 2} y={height - 4} textAnchor="middle">
          {xName}
        </text>
        {placed.map((s) => (
          <g key={s.name}>
            <path
              className="range"
              d={`M${x(s.xAt[0])} ${y(s.y)}H${x(s.xAt[1])}M${x(s.x)} ${y(s.yAt[0])}V${y(s.yAt[1])}`}
            />
            <circle className="dot" cx={x(s.x)} cy={y(s.y)} r={6} />
            <text
              className="name"
              x={x(s.x) + (s.flip ? -12 : 12)}
              y={s.at}
              textAnchor={s.flip ? "end" : "start"}
            >
              {s.name}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
