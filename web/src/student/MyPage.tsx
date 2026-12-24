import { useEffect, useRef, useState } from "react";
import { call, download, useApi, useSend } from "../api";
import { Arrow, Icon } from "../icons";
import { to } from "../route";
import type { Contest, Language, MyPage as Page } from "../types";
import { Button, useSession, useTitle } from "../ui";
import { day } from "../words";
import { WORDS, ends, firstLanguage, keepLanguage } from "./words";

/** A student's own page. The server sends no score, so there is none here to show. */
export default function MyPage({ id, leave }: { id: string | null; leave: () => void }) {
  const { me } = useSession();
  const [language, setLanguage] = useState<Language>(firstLanguage);
  const t = WORDS[language];
  const at = `/students/${encodeURIComponent(id ?? "")}`;
  const page = useApi<Page>(id ? `${at}/page?language=${language}` : null);
  const pdf = useSend();
  useTitle(t.title);
  useEffect(() => {
    document.documentElement.lang = language;
    return () => {
      document.documentElement.lang = "en";
    };
  }, [language]);

  // Staff may look, but only the student writes here (without keys everybody is the same person)
  const preview = me.role !== "student" && me.key_needed;
  const parts = page.data?.parts ?? [];
  const of = (kind: string) => parts.filter((p) => p.kind === kind);
  const steps = of("step");
  return (
    <div className="mine">
      <header>
        <strong className="brand">XAI-ED</strong>
        <label>
          {t.language}
          <select
            value={language}
            onChange={(e) => {
              setLanguage(e.target.value as Language);
              keepLanguage(e.target.value as Language);
            }}
          >
            <option value="en" lang="en">English</option>
            <option value="es" lang="es">Español</option>
            <option value="fr" lang="fr">Français</option>
          </select>
        </label>
      </header>
      {me.role !== "student" && id && (
        <nav aria-label={t.back}>
          <a className="link" href={to("students", id)}>
            <Icon name="back" />
            {t.back}
          </a>
          {preview && (
            <p className="small">This is what the student sees. Only the student can write here.</p>
          )}
        </nav>
      )}
      {!page.data && !page.error && (
        <section>
          <p role="status">{t.loading}</p>
          <span className="ghost" />
          <span className="ghost" style={{ width: "70%" }} />
        </section>
      )}
      {page.error && !page.data && (
        <section role="alert">
          <h1 style={{ fontSize: 24 }}>{t.failed}</h1>
          <Button icon="retry" onClick={page.reload}>
            {t.again}
          </Button>
        </section>
      )}
      {page.data && (
        <main className="stack" style={{ gap: 10 }} tabIndex={-1}>
          <Banner contests={page.data.contests} language={language} />
          <section className="hero">
            <h1>{t.title}</h1>
            {of("open").map((p) => (
              <p key={p.text}>{p.text}</p>
            ))}
          </section>
          {of("strength").length > 0 && (
            <section className="strength sun">
              {of("strength").map((p) => (
                <p key={p.text}>
                  <Icon name="rising" size={34} />
                  {p.text}
                </p>
              ))}
            </section>
          )}
          {steps.length > 0 && (
            <section className="steps">
              <h2>{t.steps}</h2>
              <ol>
                {steps.map((p) => {
                  const [a, b] =
                    p.from !== undefined && p.to !== undefined
                      ? ends(p.feature, p.from, p.to, language)
                      : [];
                  return (
                    <li key={p.text}>
                      {p.text}
                      {a && (
                        // The sentence above says the same, so it is read only once
                        <div className="from-to" aria-hidden="true">
                          <span>{a}</span>
                          <Arrow />
                          <span>{b}</span>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
            </section>
          )}
          {of("support").length > 0 && (
            <section className="school">
              {of("support").map((p) => (
                <p key={p.text}>{p.text}</p>
              ))}
            </section>
          )}
          <section className="estimate">
            {of("close").map((p) => (
              <p key={p.text}>{p.text}</p>
            ))}
            <Conversation
              at={at}
              contests={page.data.contests}
              language={language}
              onSent={page.reload}
              locked={preview}
            />
          </section>
          <section className="foot">
            <details>
              <summary>{t.based}</summary>
              <p style={{ paddingBottom: 12 }}>{t.basedText}</p>
              <ul>
                {page.data.record.map((r) => (
                  <li key={r.feature}>
                    {r.value === null
                      ? `${t.record[r.feature]?.(0).split(":")[0]?.trim()}: ${t.missing}`
                      : t.record[r.feature]?.(r.value)}
                  </li>
                ))}
              </ul>
            </details>
            <button
              type="button"
              aria-busy={pdf.busy}
              onClick={() =>
                pdf.send(() =>
                  download(`${at}/report.pdf?model=${me.live_model}&language=${language}`, "my-page.pdf"),
                )
              }
            >
              <Icon name="save" size={20} />
              {pdf.busy ? t.preparing : t.pdf}
            </button>
            {pdf.error && <p role="alert">{pdf.error}</p>}
            {me.key_needed && me.role === "student" && (
              <button type="button" onClick={leave}>
                {t.out}
              </button>
            )}
          </section>
          {me.simulated && (
            <p className="small" style={{ textAlign: "center" }}>
              {t.simulated}
            </p>
          )}
        </main>
      )}
    </div>
  );
}

function Banner({ contests, language }: { contests: Contest[]; language: Language }) {
  const t = WORDS[language];
  const last = contests[0];
  if (!last) return null;
  return (
    <section className="banner" role="status">
      <Icon name={last.answer ? "talk" : "check"} size={28} />
      <div>
        <strong>{last.answer ? t.answered : t.sent}</strong>
        <p>{last.answer ? `${last.answer.by}, ${day(last.answer.at, language)}` : t.sentText}</p>
        <button
          type="button"
          className="link"
          onClick={() => {
            const box = document.getElementById("conversation");
            box?.scrollIntoView();
            box?.focus({ preventScroll: true });
          }}
        >
          {last.answer ? t.readAnswer : t.seeSent}
        </button>
      </div>
    </section>
  );
}

/** What the student wrote, what the advisor answered, and a box to write (again). */
function Conversation({
  at,
  contests,
  language,
  onSent,
  locked,
}: {
  at: string;
  contests: Contest[];
  language: Language;
  onSent: () => void;
  locked: boolean;
}) {
  const t = WORDS[language];
  const [writing, setWriting] = useState(false);
  const [note, setNote] = useState("");
  const [message, setMessage] = useState("");
  const work = useSend();
  const box = useRef<HTMLTextAreaElement>(null);
  const last = contests[0];
  useEffect(() => {
    if (writing) box.current?.focus();
  }, [writing]);
  function send() {
    if (!note.trim()) {
      setMessage(t.empty);
      box.current?.focus();
      return;
    }
    setMessage("");
    void work.send(async () => {
      await call(`${at}/contest`, { json: { note } });
      setNote("");
      setWriting(false);
      onSent();
    });
  }
  return (
    <div id="conversation" className="stack" style={{ gap: 16 }} tabIndex={-1}>
      {[...contests].reverse().map((c) => (
        <div key={c.id} className="stack" style={{ gap: 12 }}>
          <div className="stack" style={{ gap: 6 }}>
            <h2>{t.told}</h2>
            <p className="words">{c.note}</p>
            <p className="small muted">{t.sentOn(day(c.at, language))}</p>
          </div>
          {c.answer && (
            <div className="reply sun">
              <h2>{t.answer}</h2>
              <p>{c.answer.note}</p>
              <span className="small">
                {c.answer.by}, {day(c.answer.at, language)}
              </span>
            </div>
          )}
        </div>
      ))}
      {!last || writing ? (
        <>
          <label className="field">
            {t.what}
            <textarea
              ref={box}
              rows={4}
              maxLength={2000}
              value={note}
              disabled={locked}
              onChange={(e) => setNote(e.target.value)}
            />
          </label>
          <Button large disabled={locked} busy={work.busy && t.sending} onClick={send}>
            {t.send}
          </Button>
          {(work.error ?? message) && (
            <p role="alert" className="message">
              {work.error ?? message}
            </p>
          )}
        </>
      ) : (
        <Button kind="second" large disabled={locked} onClick={() => setWriting(true)}>
          {last.answer ? t.writeBack : t.add}
        </Button>
      )}
      {!last?.answer && (
        <div className="waiting">
          <h2>{t.answer}</h2>
          <p>{last ? t.soon : t.later}</p>
        </div>
      )}
    </div>
  );
}
