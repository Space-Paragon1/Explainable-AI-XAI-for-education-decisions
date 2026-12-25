import { useState } from "react";
import { type Frame, HOME, Top } from "./App";
import { SupportList } from "./advisor/parts";
import { to } from "./route";
import type { Role } from "./types";
import { Notice, useSession, useTitle } from "./ui";
import { CAPTIONS, outlook } from "./words";

/** Nobody has this number: no simulated class is that large. */
const ID = "S12345";

type Staff = Exclude<Role, "admin" | "student">;
const AREAS: Record<Staff, { name: string; first: string; asks: string }> = {
  advisor: {
    name: "Advisor",
    first: "See today's students",
    asks: "Which students need help today, and why?",
  },
  equity: {
    name: "Equity",
    first: "Open the equity review",
    asks: "Does it treat groups of students fairly?",
  },
  researcher: {
    name: "Research",
    first: "Open the research pages",
    asks: "How often is it right, and can its reasons be trusted?",
  },
};

/** What this is, for somebody who has never seen it: one invented student, from estimate to decision. */
export default function Welcome({ tools }: Pick<Frame, "tools">) {
  const { me } = useSession();
  const own: Staff = me.role === "admin" || me.role === "student" ? "advisor" : me.role;
  useTitle("What is this?");
  return (
    <div className="app">
      <Top nav={[]} at="welcome">
        {tools}
      </Top>
      <main className="welcome" tabIndex={-1}>
        <header>
          <h1>XAI-ED shows which students may need help, and why</h1>
          <p>
            It reads what a school already records, such as quiz results, attendance and study time,
            and points out students who may be falling behind. It gives its reasons and says what
            could help. A person always decides.
          </p>
          <a className="btn large" href={to(...HOME[own])}>
            {AREAS[own].first}
          </a>
        </header>
        <Example />
        <div className="sheet">
          <section className="stack">
            <h2 className="section-title">Words you will see</h2>
            <dl className="words">
              <dt>{me.capacity ?? 8} fit in today</dt>
              <dd>How many students an advisor has time for in one day. The others wait.</dd>
              <dt>145 places</dt>
              <dd>
                How much would still have to change, counted as places the student would climb in
                the class. More places are harder to reach.
              </dd>
              <dt>Talk first</dt>
              <dd>The computer found no plan that would be enough. The student may know what would help.</dd>
              <dt>Uncertain</dt>
              <dd>This reason changes when the estimate is made again. Ask about it; do not rely on it.</dd>
              <dt>Has objected</dt>
              <dd>The student has read what the system says and disagrees. An advisor answers.</dd>
            </dl>
          </section>
          {me.role === "admin" && (
            <section className="stack">
              <h2 className="section-title">Three ways to look at it</h2>
              <ul className="areas">
                {(Object.keys(AREAS) as Staff[]).map((area) => (
                  <li key={area}>
                    <a href={to(...HOME[area])}>{AREAS[area].name}</a>
                    {AREAS[area].asks}
                  </li>
                ))}
              </ul>
              <p className="muted">On every page, “Area” at the top right takes you to the others.</p>
            </section>
          )}
          {me.simulated && (
            <Notice look="outline">
              Every student here is simulated{me.demo && ", and nothing you do is saved"}. XAI-ED has
              not been tried in a real school yet, so do not use it to decide about real people.
            </Notice>
          )}
        </div>
      </main>
    </div>
  );
}

/** The three things that happen, in their order and as they look on the advisor's page. */
function Example() {
  const [support, setSupport] = useState<boolean | null>(null);
  return (
    <section aria-labelledby="example">
      <h2 id="example" className="section-title">
        How it works, with one invented student
      </h2>
      <ol className="steps">
        <li>
          <h3>First, it estimates</h3>
          <p className="panel-title">
            {ID} {outlook(0.8)}
          </p>
          <p>
            {ID} is a student's number, shown instead of a name. To miss mastery is to finish the
            course without having learned enough of it.
          </p>
          <p>It is an estimate from records. It can be wrong.</p>
        </li>
        <li>
          <h3>Then it says why, and what could help</h3>
          <ul className="facts">
            <li>
              <strong>42</strong>
              {CAPTIONS.avg_quiz_score}
            </li>
            <li>
              <strong>55%</strong>
              {CAPTIONS.attendance_rate}
            </li>
          </ul>
          <SupportList items={["tutoring"]} />
        </li>
        <li className="sun">
          <h3>Last, a person decides</h3>
          <p className="panel-title">Does {ID} get support?</p>
          <div role="group" aria-label={`Does ${ID} get support?`} className="yes-no">
            {[true, false].map((choice) => (
              <button
                key={String(choice)}
                type="button"
                aria-pressed={support === choice}
                onClick={() => setSupport(choice)}
              >
                {choice ? "Yes" : "No"}
              </button>
            ))}
          </div>
          <p role="status">
            {support === null
              ? "Try it. This one is only an example."
              : support
                ? `You agree with the computer. An advisor would now offer ${ID} tutoring.`
                : "You know something the computer does not. An advisor would now give a short reason."}
          </p>
        </li>
      </ol>
    </section>
  );
}
