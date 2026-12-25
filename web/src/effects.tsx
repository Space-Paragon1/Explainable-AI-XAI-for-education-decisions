import { Fragment, type ReactNode } from "react";
import type { Feature } from "./types";
import { NAMES } from "./words";

export const signed = (v: number, digits = 2) =>
  `${v < 0 ? "\u2212" : "+"}${Math.abs(v).toFixed(digits)}`;

interface Effect {
  feature: Feature;
  effect: number;
  margin?: number | null;
}

/**
 * Bars from the middle: left lowers the chance of mastery, right raises it. The thin line, where
 * there is one, is how far a bar moves when the model is trained again. `aside` is for people who
 * cannot see the table beside it.
 */
export function Effects({
  reasons,
  aside,
}: {
  reasons: Effect[];
  aside?: (f: Feature) => ReactNode;
}) {
  const reach = Math.max(1e-6, ...reasons.map((r) => Math.abs(r.effect) + (r.margin ?? 0)));
  const at = (v: number) => 50 + (50 * v) / reach;
  return (
    <div className="effect">
      {reasons.map(({ feature, effect, margin = null }) => (
        <Fragment key={feature}>
          <span>
            {NAMES[feature]}
            {aside && <span className="sr">, {aside(feature)}</span>}
          </span>
          <span className="lane" aria-hidden="true">
            <i
              className={effect < 0 ? "down" : "up"}
              style={{ left: `${Math.min(50, at(effect))}%`, width: `${Math.abs(at(effect) - 50)}%` }}
            />
            {margin !== null && (
              <b
                style={{
                  left: `${at(effect - margin)}%`,
                  width: `${at(margin) - at(-margin)}%`,
                }}
              />
            )}
          </span>
          <span>
            {signed(effect)}
            {margin !== null && ` ± ${margin.toFixed(2)}`}
          </span>
        </Fragment>
      ))}
    </div>
  );
}
