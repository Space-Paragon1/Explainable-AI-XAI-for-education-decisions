import { type ReactNode, useState } from "react";
import { call, useSend } from "../api";
import type { StudyAbout } from "../types";
import { Button } from "../ui";
import { percent } from "../words";
import { Header, useStart } from "./Study";

const QUESTIONS = {
  experience: {
    text: "How long have you advised or taught students?",
    answers: { under_3: "Less than 3 years", "3_to_10": "3 to 10 years", over_10: "More than 10 years" },
  },
  work: {
    text: "What describes your work best?",
    answers: { advisor: "Academic advisor", tutor: "Tutor", teacher: "Teacher or lecturer", other: "Something else" },
  },
  institution: {
    text: "Where do you work?",
    answers: { university: "University", college: "College", school: "School", other: "Somewhere else" },
  },
};
type Name = keyof typeof QUESTIONS;

/** The information sheet and consent, three questions, and what to do. Nothing is stored before "Begin". */
export function Welcome({ study, enter }: { study: StudyAbout; enter: (code: string) => void }) {
  const [page, setPage] = useState(0);
  const [agreed, setAgreed] = useState(false);
  const [about, setAbout] = useState<Partial<Record<Name, string>>>({});
  const [message, setMessage] = useState("");
  const work = useSend();
  const next = (ready: boolean, problem: string) => {
    setMessage(ready ? "" : problem);
    if (ready) setPage(page + 1);
  };
  const names = Object.keys(QUESTIONS) as Name[];

  if (page === 0)
    return (
      <Page
        title={study.title}
        preview={study.preview}
        message={message}
        button="Agree and go on"
        go={() => next(agreed, "Tick the box first, if you agree.")}
      >
        <p>You are invited to a study by {study.who}. Please read this before you decide.</p>
        <Point title="What you do">
          You judge {study.cases} invented students: should they be offered support? You decide first
          on your own, then after seeing what a prediction software says. Some people also see an
          explanation. Three pages only check that the questions are read. It takes about{" "}
          {study.minutes} minutes.
        </Point>
        <Point title="The software makes mistakes">We will tell you how many at the end.</Point>
        <Point title="Your data">
          We store your answers, how long you took, and three facts about your work. We do not ask for
          or store your name or address. We publish the answers so that others can check our results.
          Nobody can tell from them who you are.
        </Point>
        <Point title="Your choice">
          You can stop at any time and are paid {study.pay} even then. Because we do not store your
          name, we cannot find your answers to delete them once you have finished.
        </Point>
        <Point title="Contact">
          Questions: {study.contact}. Complaints: {study.complaints}
          {study.approval && `, reference ${study.approval}`}.
        </Point>
        <label className="choice">
          <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />I am
          18 or older, I have read this, and I agree to take part.
        </label>
      </Page>
    );
  if (page === 1)
    return (
      <Page
        title="About your work"
        preview={study.preview}
        message={message}
        button="Go on"
        go={() => next(names.every((n) => about[n]), "Answer all three questions first.")}
      >
        {names.map((name) => (
          <fieldset key={name}>
            <legend>{QUESTIONS[name].text}</legend>
            {Object.entries(QUESTIONS[name].answers).map(([key, text]) => (
              <label key={key} className="choice">
                <input
                  type="radio"
                  name={name}
                  checked={about[name] === key}
                  onChange={() => setAbout({ ...about, [name]: key })}
                />
                {text}
              </label>
            ))}
          </fieldset>
        ))}
      </Page>
    );
  return (
    <Page
      title="How it works"
      preview={study.preview}
      message={work.error ?? ""}
      button="Begin"
      busy={work.busy && "Starting…"}
      go={() =>
        work.send(async () => {
          const made = await call<{ code: string }>("/study/join", {
            json: { agreed: true, ...about },
          });
          enter(made.code);
        })
      }
    >
      <Point title="Who should get support">
        Students whose chance of mastering the course is below {percent(study.threshold)}. That is
        true of about {percent(study.share_in_need)} of the students you will see.
      </Point>
      <Point title="First on your own">
        You see a student's records in the first six weeks. Decide whether to offer support, and say
        how sure you are.
      </Point>
      <Point title="Then with the software">
        You see what the software says about the same student, and decide again. Keep your answer or
        change it. The last answer counts.
      </Point>
      <p>There is no time limit. Take a break whenever you like.</p>
    </Page>
  );
}

function Point({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="stack" style={{ gap: 4 }}>
      <h2>{title}</h2>
      <p>{children}</p>
    </section>
  );
}

function Page({
  title,
  preview,
  message,
  button,
  busy,
  go,
  children,
}: {
  title: string;
  preview: boolean;
  message: string;
  button: string;
  busy?: string | false;
  go: () => void;
  children: ReactNode;
}) {
  const start = useStart(title);
  return (
    <div className="app">
      <Header preview={preview} />
      <main className="sheet">
        <div className="reading">
          <h1 {...start}>{title}</h1>
          {children}
          <Button large busy={busy} onClick={go}>
            {button}
          </Button>
          <p role="status" className="message">
            {message}
          </p>
        </div>
      </main>
    </div>
  );
}
