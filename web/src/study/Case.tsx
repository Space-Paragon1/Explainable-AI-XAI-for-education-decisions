import { type ReactNode, useState } from "react";
import { Goal, changesOf } from "../advisor/parts";
import { Effects } from "../effects";
import type { CaseTurn, CheckTurn, QuestionsTurn, Software } from "../types";
import { Button, Notice, Scroll } from "../ui";
import { NAMES, percent, value } from "../words";
import { type Answer, useStart } from "./Study";

interface Saving {
  answer: Answer;
  busy: boolean;
  error: string | null;
}
const yes = (support: boolean) => (support ? "Yes" : "No");

/** One student: the records, then (once the first answer is saved) what the software says. */
export function Case({
  turn,
  threshold,
  answer,
  busy,
  error,
}: { turn: CaseTurn; threshold: number } & Saving) {
  const { number, of, first, software, record } = turn;
  const [support, setSupport] = useState<boolean | null>(null);
  const [sure, setSure] = useState<number | null>(null);
  const [message, setMessage] = useState("");
  const start = useStart(`Student ${number} of ${of}${software ? ", with the software" : ""}`);

  function save() {
    if (support === null) return setMessage("Choose Yes or No first.");
    if (sure === null) return setMessage("Say how sure you are first.");
    setMessage("");
    return answer({ support, sure });
  }
  return (
    <div className="board">
      <main tabIndex={-1}>
        <div className="stack">
          <h1 {...start}>
            Student {number} of {of}
          </h1>
          <progress className="way" value={number - (software ? 0.5 : 1)} max={of} aria-label="Your way through the study" />
        </div>
        {software && <Says software={software} />}
        <section className="stack">
          <h2>Records from the first six weeks</h2>
          <Scroll label="Records">
            <table>
              <thead>
                <tr>
                  <th scope="col">Record</th>
                  <th scope="col" className="num">
                    This student
                  </th>
                  <th scope="col" className="num">
                    Student in the middle
                  </th>
                </tr>
              </thead>
              <tbody>
                {record.map((r) => (
                  <tr key={r.feature}>
                    <th scope="row">{NAMES[r.feature]}</th>
                    <td className="num">
                      <strong>{value(r.feature, r.value)}</strong>
                    </td>
                    <td className="num">{value(r.feature, r.typical)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
          <p className="muted">
            Study time is per week, quiz results are out of 100, and stress goes from 0 to 1. Half of
            all students lie above the student in the middle, and half below.
          </p>
        </section>
      </main>
      <aside className="sun panel" aria-label="Your decision">
        <h2 className="panel-title">
          {first ? "Decide again: offer support?" : "Should this student be offered support?"}
        </h2>
        <p>
          {first
            ? `You said ${yes(first.support)}, ${first.sure}% sure. Keep your answer or change it.`
            : `Yes, if you think the chance of mastering the course is below ${percent(threshold)}.`}
        </p>
        <YesNo of="Offer support?" chosen={support} choose={setSupport} />
        <Sure value={sure} set={setSure} />
        <Button large busy={busy && "Saving…"} onClick={save}>
          {first ? "Save and go on" : "Save and see the software"}
        </Button>
        <p role="status" className="message">
          {error ?? message}
        </p>
      </aside>
    </div>
  );
}

function YesNo({
  of,
  chosen,
  choose,
}: {
  of: string;
  chosen: boolean | null;
  choose: (support: boolean) => void;
}) {
  return (
    <div role="group" aria-label={of} className="yes-no">
      {[true, false].map((v) => (
        <button key={yes(v)} type="button" aria-pressed={chosen === v} onClick={() => choose(v)}>
          {yes(v)}
        </button>
      ))}
    </div>
  );
}

/** From a guess to certain. It shows no number until somebody has touched it. */
function Sure({ value: sure, set }: { value: number | null; set: (sure: number) => void }) {
  return (
    <label className="stack" style={{ gap: 0 }}>
      <span className="between" style={{ flexWrap: "nowrap" }}>
        <strong>How sure are you?</strong>
        <strong>{sure === null ? "Not set yet" : `${sure}%`}</strong>
      </span>
      <input
        type="range"
        min={0}
        max={100}
        step={5}
        value={sure ?? 50}
        aria-valuetext={sure === null ? "Not set yet" : `${sure}% sure`}
        onChange={(e) => set(Number(e.target.value))}
        // Staying in the middle changes nothing, but it is an answer too
        onPointerUp={(e) => set(Number(e.currentTarget.value))}
        onKeyUp={(e) => e.key !== "Tab" && set(Number(e.currentTarget.value))}
      />
      <span className="ends" style={{ color: "inherit" }}>
        <span>A pure guess</span>
        <span>Certain</span>
      </span>
    </label>
  );
}

function Says({ software }: { software: Software }) {
  return (
    <section className="stack says">
      <h2>What the software says</h2>
      <p className="lead" style={{ color: "inherit" }}>
        <strong className="big">{percent(1 - software.at_risk)}</strong> chance of mastering the course.
        It {software.suggests_support ? "suggests support." : "does not suggest support."}
      </p>
      <Why software={software} />
    </section>
  );
}

/** The explanation of the person's condition; nothing for those who see the estimate alone. */
function Why({ software }: { software: Software }): ReactNode {
  const { reasons, plans, sentences, suggests_support } = software;
  if (reasons)
    return (
      <>
        <h3>What counted, and how much</h3>
        <Effects reasons={reasons} />
        <p className="muted">
          Bars to the left lower the chance, bars to the right raise it. Longer bars counted more.
          {reasons.some((r) => r.margin !== undefined) &&
            " The thin line shows how far a bar moves when the software learns again from other students. Where it crosses the middle, the software is not sure that the record counts that way."}
        </p>
      </>
    );
  if (plans)
    return (
      <>
        <h3>What this student could change</h3>
        {plans.length > 0 ? (
          <>
            <p>
              With any one of these, the software would no longer suggest support. The first bar is the
              start, the second is the goal.
            </p>
            <ol className="columns">
              {plans.map((p, i) => (
                <li key={i} className="stack">
                  <strong>Way {i + 1}</strong>
                  {changesOf(p.changes).map(([f, c]) => (
                    <Goal key={f} feature={f} from={c.from} to={c.to} />
                  ))}
                </li>
              ))}
            </ol>
          </>
        ) : (
          <p>
            {suggests_support
              ? "The software found no set of changes that would be enough."
              : "Nothing: the software does not suggest support, so it looks for no changes."}
          </p>
        )}
      </>
    );
  if (sentences)
    return (
      <>
        <h3>Why</h3>
        <ul className="stack">
          {sentences.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ul>
      </>
    );
  return null;
}

/** Is the page being read? The page says which answer it wants. */
export function Check({ turn, answer, busy, error }: { turn: CheckTurn } & Saving) {
  const [support, setSupport] = useState<boolean | null>(null);
  const [message, setMessage] = useState("");
  const start = useStart("A quick check");
  return (
    <main className="sheet">
      <div className="reading">
        <h1 {...start}>A quick check</h1>
        <p>
          This is not about a student. It shows us that the page is being read. Please choose{" "}
          <strong>{yes(turn.choose)}</strong>.
        </p>
        <YesNo of="Your answer" chosen={support} choose={setSupport} />
        <Button
          large
          busy={busy && "Saving…"}
          onClick={() => (support === null ? setMessage("Choose an answer first.") : answer({ support }))}
        >
          Go on
        </Button>
        <p role="status" className="message">
          {error ?? message}
        </p>
      </div>
    </main>
  );
}

export function Questions({ turn, answer, busy, error }: { turn: QuestionsTurn } & Saving) {
  const [given, setGiven] = useState<Record<number, number>>({});
  const [message, setMessage] = useState("");
  const { questions, scale } = turn;
  const start = useStart("The explanations you saw");
  return (
    <main className="sheet">
      <div className="reading">
        <h1 {...start}>The explanations you saw</h1>
        <p>How far do you agree?</p>
        {questions.map((q, i) => (
          <fieldset key={q}>
            <legend>{q}</legend>
            <div className="scale">
              {scale.map((text, j) => (
                <label key={text} className="choice">
                  <input
                    type="radio"
                    name={`q${i}`}
                    checked={given[i] === j + 1}
                    onChange={() => setGiven({ ...given, [i]: j + 1 })}
                  />
                  {text}
                </label>
              ))}
            </div>
          </fieldset>
        ))}
        <Button
          large
          busy={busy && "Saving…"}
          onClick={() => {
            const open = questions.findIndex((_, i) => given[i] === undefined);
            if (open >= 0) return setMessage(`Question ${open + 1} has no answer yet.`);
            return answer({ answers: questions.map((_, i) => given[i] ?? 0) });
          }}
        >
          Finish
        </Button>
        <p role="status" className="message">
          {error ?? message}
        </p>
        {questions.length > 8 && <Notice>Your answers are kept until you press Finish.</Notice>}
      </div>
    </main>
  );
}
