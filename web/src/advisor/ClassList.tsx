import { type ChangeEvent, useState } from "react";
import { call, useSend } from "../api";
import { Icon } from "../icons";
import { to } from "../route";
import type { ClassList as Answer } from "../types";
import { Notice, useSession, useTitle } from "../ui";
import { NAMES, chance, list, percent, plural } from "../words";
import { useModel } from "./model";

/** Estimates for a class list. They are shown here and kept nowhere. */
export function ClassList() {
  const model = useModel();
  const { exact } = useSession();
  const [file, setFile] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const work = useSend();
  useTitle("Class list");

  function read(e: ChangeEvent<HTMLInputElement>) {
    const chosen = e.target.files?.[0];
    e.target.value = ""; // so that the same file can be sent again once it is mended
    if (!chosen) return;
    setFile(chosen.name);
    setAnswer(null);
    void work.send(async () => {
      setAnswer(
        await call<Answer>(`/batch/csv?model=${model}`, {
          body: new Blob([await chosen.arrayBuffer()], { type: "text/csv" }),
        }),
      );
    });
  }
  const flagged = answer?.predictions.filter((p) => p.flagged_at_risk) ?? [];
  return (
    <>
      <nav className="under-top" aria-label="Back">
        <a className="link" href={to("caseload")}>
          <Icon name="back" />
          Today's list
        </a>
      </nav>
      <main className="sheet" tabIndex={-1}>
        <h1>
          {answer
            ? `The model suggests support for ${flagged.length} of ${plural(answer.predictions.length, "student")}`
            : "Upload a class list"}
        </h1>
        <p className="lead" style={{ maxWidth: "70ch" }}>
          A CSV file with one row per student: student_id and the ten course records. The estimates
          appear on this page only. They are not saved and do not join the queue.
        </p>
        <div className="row">
          <label className="btn" style={{ position: "relative" }}>
            <Icon name="upload" />
            {work.busy ? "Reading…" : answer ? "Choose another file" : "Choose a file"}
            <input type="file" accept=".csv,text/csv" className="sr" onChange={read} disabled={work.busy} />
          </label>
          <span role="status">{file}</span>
        </div>
        {work.error && (
          <div role="alert">
            <Notice icon="warning" look="sun">
              {work.error}
            </Notice>
          </div>
        )}
        {answer && answer.problems.length > 0 && (
          <Notice icon="warning" look="sun">
            {plural(answer.problems.length, "row")} could not be used:
            <ul>
              {answer.problems.slice(0, 20).map((p, i) => (
                <li key={i}>
                  Line {p.line}, {p.column}: {p.problem}
                </li>
              ))}
              {answer.problems.length > 20 && <li>And {answer.problems.length - 20} more.</li>}
            </ul>
          </Notice>
        )}
        {answer && answer.predictions.length > 0 && (
          <div className="scroll" tabIndex={0} role="region" aria-label="Estimates">
            <table style={{ minWidth: 560 }}>
              <thead>
                <tr>
                  <th scope="col">Student</th>
                  <th scope="col">Chance of missing mastery</th>
                  <th scope="col">Support suggested</th>
                  <th scope="col">Not recorded</th>
                </tr>
              </thead>
              <tbody>
                {[...answer.predictions]
                  .sort((a, b) => b.at_risk_probability - a.at_risk_probability)
                  .map((p) => (
                    <tr key={p.student_id}>
                      <th scope="row">{p.student_id}</th>
                      <td>
                        {exact
                          ? percent(p.at_risk_probability)
                          : p.flagged_at_risk
                            ? chance(p.at_risk_probability)
                            : "Unlikely"}
                      </td>
                      <td>
                        {p.conformal?.refer_to_human
                          ? "The model cannot tell"
                          : p.flagged_at_risk
                            ? "Yes"
                            : "No"}
                      </td>
                      <td>
                        {p.missing_features?.length
                          ? list(p.missing_features.map((f) => NAMES[f].toLowerCase()))
                          : "Nothing"}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </>
  );
}
