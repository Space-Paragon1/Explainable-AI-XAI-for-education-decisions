import { useEffect, useMemo, useState } from "react";
import { ApiError, call } from "../api";
import type { Feature, Student, WhatIf as Answer } from "../types";
import { Button, useSession } from "../ui";
import { NAMES, inWords, outlook, percent } from "../words";
import { suggested } from "./model";
import { changesOf } from "./parts";

const USUAL: Feature[] = ["study_time_min", "practice_completion_rate", "attendance_rate"];
type Values = Partial<Record<Feature, number>>;

/** Try another plan. The server works out the estimate; nothing is saved. */
export function WhatIf({ student }: { student: Student }) {
  const { exact } = useSession();
  const { plan, withSupport } = suggested(student.advice);
  const goals = useMemo(() => (plan ? changesOf(plan.changes) : []), [plan]);
  const start = useMemo<Values>(() => {
    const features = goals.length ? goals.map(([f]) => f) : USUAL;
    return Object.fromEntries(
      features.flatMap((f) => {
        const row = student.record.find((r) => r.feature === f);
        const from = withSupport ? row?.with_support : row?.value;
        return [[f, from ?? row?.typical ?? 0]];
      }),
    );
  }, [goals, student, withSupport]);
  const [values, setValues] = useState<Values>(start);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const features = Object.keys(start) as Feature[];
  const moved = features.filter((f) => Math.abs((values[f] ?? 0) - (start[f] ?? 0)) > 1e-9);

  useEffect(() => {
    const stop = new AbortController();
    const wait = setTimeout(() => {
      const changes = Object.fromEntries(
        (Object.keys(start) as Feature[])
          .filter((f) => values[f] !== start[f])
          .map((f) => [f, values[f]]),
      );
      call<Answer>(`/students/${encodeURIComponent(student.student_id)}/what-if`, {
        json: { model: student.model, changes, with_support: withSupport },
        signal: stop.signal,
      }).then(
        (a) => {
          if (stop.signal.aborted) return;
          setAnswer(a);
          setError(null);
        },
        (e: unknown) => {
          if (!stop.signal.aborted) setError(e instanceof ApiError ? e.message : String(e));
        },
      );
    }, 200);
    return () => {
      clearTimeout(wait);
      stop.abort();
    };
  }, [values, start, student, withSupport]);

  return (
    <>
      <p className="lead">
        Move the sliders to try a different plan. Nothing here is saved or shown to the student.
      </p>
      <div className="sliders">
        {features.map((f) => {
          const share = f.endsWith("_rate") || f === "prereq_mastery";
          const goal = goals.find(([g]) => g === f)?.[1].to;
          const now = values[f] ?? 0;
          const top = share
            ? 1
            : f === "study_time_min"
              ? Math.min(900, Math.ceil(Math.max(240, 1.5 * (goal ?? 0), start[f] ?? 0) / 60) * 60)
              : Math.max(10, Math.ceil(1.5 * (goal ?? 0)));
          return (
            <div key={f}>
              <div className="between">
                <label htmlFor={`try-${f}`}>
                  <strong>{NAMES[f]}</strong>
                </label>
                <strong>{inWords(f, now)}</strong>
              </div>
              <input
                id={`try-${f}`}
                type="range"
                min={0}
                max={top}
                step={share ? 0.01 : f === "study_time_min" ? 5 : 1}
                value={now}
                aria-valuetext={inWords(f, now)}
                onChange={(e) => setValues({ ...values, [f]: Number(e.target.value) })}
              />
              <div className="ends">
                <span>
                  {withSupport ? "Start with support" : "Today"}: {inWords(f, start[f] ?? null)}
                </span>
                {goal !== undefined && <span>Goal: {inWords(f, goal)}</span>}
              </div>
            </div>
          );
        })}
      </div>
      <div role="status" className="answer-box">
        {error ? (
          <strong>{error}</strong>
        ) : (
          answer && (
            <>
              <strong>
                {answer.enough
                  ? "This would be enough."
                  : moved.length
                    ? "This is not enough yet."
                    : "This is where the plan starts."}
              </strong>
              <span>
                {answer.enough
                  ? "The model would no longer suggest support."
                  : `The model would still say that ${student.student_id} ${outlook(answer.at_risk_probability)}.`}
                {exact &&
                  ` Chance of missing mastery ${percent(answer.at_risk_probability)}; support is suggested above ${percent(1 - answer.decision_threshold)}.`}
              </span>
            </>
          )
        )}
      </div>
      <div className="row">
        {plan && (
          <Button
            kind="second"
            onClick={() => setValues(Object.fromEntries(goals.map(([f, c]) => [f, c.to])))}
          >
            Show the suggested plan
          </Button>
        )}
        <Button kind="quiet" onClick={() => setValues(start)}>
          Back to the start
        </Button>
      </div>
    </>
  );
}
