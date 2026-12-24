import { type FormEvent, useState } from "react";
import { type Loaded, call, useApi, useSend } from "../api";
import { to } from "../route";
import type { Contest, Student } from "../types";
import { Button, State, Wait, useTitle } from "../ui";
import { NAMES, capital, day, list, mention, plural } from "../words";
import { useModel } from "./model";

// The API also knows "decision_changed"; that one is recorded on the student's page instead
const OUTCOMES: [string, string][] = [
  ["record_corrected", "A record will be corrected"],
  ["talk", "Let us talk about it"],
  ["decision_kept", "The estimate stays, and here is why"],
];
export const outcomeName = (key: string) =>
  OUTCOMES.find(([k]) => k === key)?.[1] ?? "The decision has been changed";

export function Objections({ on, chosen }: { on: Loaded<Contest[]>; chosen: string | undefined }) {
  useTitle("Objections");
  return (
    <Wait on={on} what="the objections">
      {(all) => {
        const waiting = all.filter((c) => !c.answer); // oldest first: they have waited longest
        const open = all.find((c) => c.id === chosen) ?? waiting[0];
        const shown = open?.answer ? [open, ...waiting] : waiting;
        return (
          <>
            <section className="under-top" aria-label="Waiting">
              <p>
                {waiting.length ? plural(waiting.length, "student is", "students are") : "No one is"}{" "}
                waiting for your answer
              </p>
            </section>
            {open ? (
              <div className="board">
                <nav className="list" aria-label="Objections">
                  <ul>
                    {shown.map((c) => (
                      <li key={c.id}>
                        <a href={to("objections", c.id)} aria-current={c === open || undefined}>
                          <strong>{c.student_id}</strong>
                          {c.answer ? "Answered" : `Sent ${day(c.at)}`}
                        </a>
                      </li>
                    ))}
                  </ul>
                </nav>
                <One key={open.id} contest={open} onSent={on.reload} />
              </div>
            ) : (
              <main className="sheet" tabIndex={-1}>
                <State icon="empty" title="No objections to answer" page>
                  <p>
                    When a student says that the estimate does not fit, their message appears here and
                    they move to the front of the queue.
                  </p>
                </State>
              </main>
            )}
          </>
        );
      }}
    </Wait>
  );
}

function One({ contest, onSent }: { contest: Contest; onSent: () => void }) {
  const model = useModel();
  const id = contest.student_id;
  const student = useApi<Student>(`/students/${encodeURIComponent(id)}?model=${model}`);
  return (
    <>
      <main tabIndex={-1} style={{ flexBasis: 460 }}>
        <div className="between">
          <h1>{id} says the estimate does not fit</h1>
          <a className="btn second" href={to("students", id)}>
            Full student page
          </a>
        </div>
        <section className="stack">
          <h2>The student's words</h2>
          <blockquote className="quote">{contest.note || "No message, only the records below."}</blockquote>
          {contest.about.length > 0 && (
            <p>Records they say are wrong: {list(contest.about.map((f) => NAMES[f].toLowerCase()))}.</p>
          )}
        </section>
        <section className="stack">
          <h2>What the estimate used</h2>
          {student.data ? (
            <p style={{ fontSize: 16 }}>
              {capital(list(student.data.record.map((r) => mention(r.feature, r.value))))}.
            </p>
          ) : (
            <p className="muted">{student.error?.message ?? "Loading the records."}</p>
          )}
        </section>
      </main>
      <aside className="sun panel" aria-label="Your answer">
        {contest.answer ? (
          <>
            <h2 className="panel-title">Your answer</h2>
            <p>
              <strong>{outcomeName(contest.answer.outcome)}</strong>
            </p>
            <p style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{contest.answer.note}</p>
            <p>
              {contest.answer.by}, {day(contest.answer.at)}
            </p>
          </>
        ) : (
          <Reply contest={contest} onSent={onSent} />
        )}
      </aside>
    </>
  );
}

function Reply({ contest, onSent }: { contest: Contest; onSent: () => void }) {
  const [outcome, setOutcome] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [message, setMessage] = useState("");
  const work = useSend();
  function submit(e: FormEvent) {
    e.preventDefault();
    if (!outcome) return setMessage("Choose what happens next first.");
    if (!note.trim()) return setMessage("Write a message to the student first.");
    setMessage("");
    void work.send(async () => {
      await call(`/contests/${contest.id}/answer`, { json: { outcome, note } });
      window.location.hash = to("objections", contest.id); // stay with the one just answered
      onSent();
    });
  }
  return (
    <form className="stack" style={{ gap: 16 }} onSubmit={submit} noValidate>
      <h2 className="panel-title">Your answer</h2>
      <fieldset>
        <legend>What happens next?</legend>
        {OUTCOMES.map(([key, text]) => (
          <label key={key} className="choice">
            <input
              type="radio"
              name="outcome"
              checked={outcome === key}
              onChange={() => {
                setOutcome(key);
                setMessage("");
              }}
            />
            {text}
          </label>
        ))}
      </fieldset>
      <label className="field">
        Message to the student
        <textarea rows={6} maxLength={2000} value={note} onChange={(e) => setNote(e.target.value)} />
      </label>
      <p>
        The student sees your words as you write them. Leave out scores and comparisons with others.
      </p>
      <Button type="submit" large busy={work.busy && "Sending…"}>
        Send my answer
      </Button>
      <p role="status" className="message">
        {work.error ?? message}
      </p>
    </form>
  );
}
