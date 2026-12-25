import type { StudyEnd } from "../types";
import { Button, Notice, Scroll } from "../ui";
import { plural } from "../words";
import { Header, useStart } from "./Study";

const yes = (support: boolean) => (support ? "Yes" : "No");

/** What was true of each student, what the study was for, and how to reach somebody. */
export function Debriefing({ end, leave }: { end: StudyEnd; leave: () => void }) {
  const start = useStart("Thank you");
  const right = end.cases.filter((c) => c.final === c.needed_support).length;
  return (
    <div className="app">
      <Header preview={end.preview} />
      <main className="sheet">
        <div className="reading">
          <h1 {...start}>Thank you</h1>
          {end.stopped && <p>You have stopped. Your answers are left out of the results.</p>}
          <p>
            The software was right about {end.of - end.software_wrong} of the {end.of} students and
            wrong about {end.software_wrong}. We wanted to know whether explanations help people notice
            such mistakes, or make them easier to miss. Different people saw different things. You saw{" "}
            {end.saw}.
          </p>
          <p>This tested the software, not you.</p>
          {end.completion_code && (
            <Notice icon="check">
              Your completion code is <strong>{end.completion_code}</strong>. You need it to be paid.
            </Notice>
          )}
        </div>
        {end.cases.length > 0 && (
          <section className="stack">
            <h2>
              What was true. In the end you were right about {right} of{" "}
              {plural(end.cases.length, "student")}.
            </h2>
            <Scroll label="What was true">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Student</th>
                    <th scope="col">Needed support</th>
                    <th scope="col">The software said</th>
                    <th scope="col">You said first</th>
                    <th scope="col">You said in the end</th>
                  </tr>
                </thead>
                <tbody>
                  {end.cases.map((c) => (
                    <tr key={c.number}>
                      <th scope="row">{c.number}</th>
                      <td>
                        <strong>{yes(c.needed_support)}</strong>
                      </td>
                      <td>
                        {yes(c.software)}
                        {c.software !== c.needed_support && " (wrong)"}
                      </td>
                      <td>{yes(c.first)}</td>
                      <td>{yes(c.final)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          </section>
        )}
        <div className="reading">
          <p>If anything about the study bothered you, please tell us: {end.contact}.</p>
          <Button kind="second" onClick={leave}>
            Close this visit
          </Button>
        </div>
      </main>
    </div>
  );
}
