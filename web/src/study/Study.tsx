import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { ApiError, call, useApi, useSend } from "../api";
import type { StudyAbout, StudyTurn } from "../types";
import { Button, Failed, Loading, Notice, State, Wait } from "../ui";
import { Case, Check, Questions } from "./Case";
import { Debriefing } from "./Debriefing";
import { Welcome } from "./Welcome";

// The code stands for the participant. It is kept for this tab only, and goes when they leave.
const CODE = "xai-ed-study";
const as = (code: string) => ({ headers: { "X-Participant": code } });

/** The experiment in docs/study/protocol.md, from the information sheet to the debriefing. */
export default function Study() {
  const about = useApi<StudyAbout>("/study");
  // Everybody sees the same colours, whatever their computer prefers
  useEffect(() => {
    const { classList } = document.documentElement;
    classList.add("light");
    return () => classList.remove("light");
  }, []);
  const [code, setCode] = useState(() => sessionStorage.getItem(CODE));
  const enter = (code: string | null) => {
    if (code) sessionStorage.setItem(CODE, code);
    else sessionStorage.removeItem(CODE);
    setCode(code);
  };
  return (
    <Wait on={about} what="the study">
      {(study) =>
        code ? (
          <Visit study={study} code={code} leave={() => enter(null)} />
        ) : study.open ? (
          <Welcome study={study} enter={enter} />
        ) : (
          <main className="sheet">
            <State icon="empty" title="This study is closed" page>
              <p>Nobody new can take part. Thank you for your interest.</p>
            </State>
          </main>
        )
      }
    </Wait>
  );
}

export type Answer = (
  given: { support?: boolean; sure?: number; answers?: number[] },
) => Promise<void>;

function Visit({ study, code, leave }: { study: StudyAbout; code: string; leave: () => void }) {
  const [turn, setTurn] = useState<StudyTurn | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [stopping, setStopping] = useState(false);
  const work = useSend();
  const load = useCallback(async () => {
    setError(null);
    try {
      setTurn(await call<StudyTurn>("/study/now", as(code)));
    } catch (e) {
      setError(e instanceof ApiError ? e : new ApiError(0, String(e)));
    }
  }, [code]);
  useEffect(() => {
    load();
  }, [load]);

  if (error?.status === 404)
    return (
      <main className="sheet">
        <State icon="retry" title="This visit has ended" page>
          <p>We do not know this visit any more, so it cannot go on. You can start again.</p>
          <Button onClick={leave}>Start again</Button>
        </State>
      </main>
    );
  if (error)
    return (
      <main className="sheet">
        <Failed what="The study" error={error} retry={load} />
      </main>
    );
  if (!turn) return <Loading what="the study" />;
  if (turn.stage === "done") return <Debriefing end={turn} leave={leave} />;

  const answer: Answer = (given) =>
    work.send(async () => {
      try {
        const json = { step: turn.step, ...given };
        setTurn(await call<StudyTurn>("/study/answer", { json, ...as(code) }));
      } catch (e) {
        // Answered already, by a second click or in another tab: go to where they are
        if (e instanceof ApiError && e.status === 409) await load();
        else throw e;
      }
    });
  const saving = { answer, busy: work.busy, error: work.error };
  return (
    <div className="app">
      <Header preview={turn.preview}>
        <button type="button" className="link" onClick={() => setStopping(true)}>
          Stop taking part
        </button>
      </Header>
      {stopping && (
        <Stop
          pay={study.pay}
          busy={work.busy}
          stay={() => setStopping(false)}
          stop={() =>
            work.send(async () => {
              setTurn(await call<StudyTurn>("/study/stop", { method: "POST", ...as(code) }));
            })
          }
        />
      )}
      {/* A new step starts with nothing chosen */}
      {turn.stage === "case" && (
        <Case key={turn.step} turn={turn} threshold={study.threshold} {...saving} />
      )}
      {turn.stage === "check" && <Check key={turn.step} turn={turn} {...saving} />}
      {turn.stage === "questions" && <Questions turn={turn} {...saving} />}
    </div>
  );
}

/**
 * A new page or step: named in the browser's tab, seen from its top, and with the focus on its
 * heading, which a screen reader reads out. The focus would otherwise stay on the button below.
 */
export function useStart(title: string) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    document.title = `${title} · XAI-ED`;
    window.scrollTo(0, 0);
    heading.current?.focus({ preventScroll: true });
  }, [title]);
  return { ref: heading, tabIndex: -1 };
}

export function Header({ preview, children }: { preview: boolean; children?: ReactNode }) {
  return (
    <>
      <header className="top" style={{ paddingBottom: 10 }}>
        <strong className="brand">XAI-ED</strong>
        <span className="badge dashed">Invented students, not real people</span>
        <div className="tools">{children}</div>
      </header>
      {preview && (
        <section className="preview" aria-label="Preview">
          <Notice icon="warning" look="sun">
            <strong>Preview.</strong> This study has no ethics approval yet. You can look around, but
            nothing you answer counts.
          </Notice>
        </section>
      )}
    </>
  );
}

function Stop({
  pay,
  busy,
  stay,
  stop,
}: {
  pay: string;
  busy: boolean;
  stay: () => void;
  stop: () => void;
}) {
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => title.current?.focus(), []);
  return (
    <section className="sun panel" aria-label="Stop taking part">
      <h2 className="panel-title" ref={title} tabIndex={-1}>
        Do you want to stop?
      </h2>
      <p>
        You need no reason, and you are paid all the same: {pay}. We leave out the answers of people
        who stop. You cannot come back to this visit.
      </p>
      <div className="row">
        <Button busy={busy && "Stopping…"} onClick={stop}>
          Stop now
        </Button>
        <button type="button" className="again" style={{ padding: "0 20px" }} onClick={stay}>
          Go on
        </button>
      </div>
    </section>
  );
}
