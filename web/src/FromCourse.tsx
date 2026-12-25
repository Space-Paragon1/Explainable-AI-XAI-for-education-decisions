import { useEffect, useRef, useState } from "react";
import { ApiError, call, setKey } from "./api";
import { Loading, State } from "./ui";

const AGAIN = "Go back to your course page and open XAI-ED there again.";
const PROBLEMS: Record<string, [title: string, text: string]> = {
  expired: ["This link has been used", `It works once and only for a moment. ${AGAIN}`],
  refused: [
    "Your course page could not prove who you are",
    `${AGAIN} If this happens a second time, tell whoever looks after your course page.`,
  ],
  setup: [
    "XAI-ED is not set up for your course page yet",
    "Tell whoever looks after it. You cannot solve this yourself.",
  ],
  unknown_person: [
    "We do not know you here",
    "Students see their own page, and staff need to be on a list. If you should be able to get in, ask whoever looks after XAI-ED at your school.",
  ],
};
const OTHER = ["XAI-ED could not be opened", AGAIN] as const;

/** Somebody has come from Canvas or Moodle with a ticket, or was turned away there. */
export default function FromCourse({ said: [ticket = "", why = ""] }: { said: string[] }) {
  const [problem, setProblem] = useState<string | null>(ticket === "problem" ? why : null);
  const used = useRef("");
  useEffect(() => {
    if (ticket === "problem" || used.current === ticket) return;
    used.current = ticket; // it works once: asking twice would turn them away
    call<{ key: string }>("/lti/session", { json: { ticket } }).then(
      ({ key }) => {
        setKey(key);
        window.location.replace("#/"); // the ticket is not left in the history
      },
      (e: unknown) => setProblem(e instanceof ApiError && e.status === 404 ? "expired" : "other"),
    );
  }, [ticket]);
  if (problem === null) return <Loading what="XAI-ED" />;
  const [title, text] = PROBLEMS[problem] ?? OTHER;
  return (
    <main className="sheet">
      <State icon="retry" title={title} page>
        <p>{text}</p>
      </State>
    </main>
  );
}
