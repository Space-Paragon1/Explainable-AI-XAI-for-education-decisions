import { useEffect, useRef, useState } from "react";
import { call, useSend } from "../api";
import type { Decision } from "../types";
import { Button } from "../ui";
import { REASONS } from "../words";

/**
 * The advisor's decision. Nothing is chosen beforehand; going against the model needs a reason,
 * because that is how the school learns what the model does not know.
 */
export function Decide({
  id,
  model,
  flagged,
  cannotTell,
  decision,
  onSaved,
}: {
  id: string;
  model: string;
  flagged: boolean;
  cannotTell: boolean;
  decision: Decision | null;
  onSaved: () => void;
}) {
  const [saved, setSaved] = useState(decision);
  const [changing, setChanging] = useState(false);
  const [support, setSupport] = useState<boolean | null>(null);
  const [reason, setReason] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [message, setMessage] = useState("");
  const work = useSend();
  const done = useRef<HTMLHeadingElement>(null);
  const fresh = useRef(false); // recorded just now, so say so and move there
  const against = support !== null && support !== flagged;
  const other = flagged ? "No" : "Yes"; // the answer that goes against the model

  useEffect(() => {
    if (fresh.current && saved && !changing) done.current?.focus();
  }, [saved, changing]);

  function record() {
    if (support === null) return setMessage("Choose Yes or No first.");
    if (against && !reason) return setMessage("Choose a reason first.");
    if (against && reason === "other" && !note.trim()) return setMessage("Write a short note first.");
    setMessage("");
    return work.send(async () => {
      const made = await call<Decision>("/decisions", {
        json: {
          student_id: id,
          model,
          support,
          reason: against ? reason : null,
          note: against ? note : "",
        },
      });
      fresh.current = true;
      setSaved(made);
      setChanging(false);
      onSaved();
    });
  }

  if (saved && !changing)
    return (
      <>
        <h2 className="panel-title" ref={done} tabIndex={-1}>
          {id} {saved.support ? "gets support." : "does not get support for now."}
        </h2>
        <p role="status">Your decision is recorded.</p>
        <button
          type="button"
          className="again"
          onClick={() => {
            setSupport(null);
            setReason(null);
            setNote("");
            setChanging(true);
          }}
        >
          Change my decision
        </button>
      </>
    );
  return (
    <>
      <h2 className="panel-title">Does {id} get support?</h2>
      <p>
        {cannotTell
          ? "The model cannot tell, so it makes no suggestion. You decide."
          : flagged
            ? "The model suggests support. You decide."
            : "The model does not suggest support. You decide."}
      </p>
      <div role="group" aria-label={`Does ${id} get support?`} className="yes-no">
        {[true, false].map((choice) => (
          <button
            key={String(choice)}
            type="button"
            aria-pressed={support === choice}
            onClick={() => {
              setSupport(choice);
              setMessage("");
            }}
          >
            {choice ? "Yes" : "No"}
          </button>
        ))}
      </div>
      {against ? (
        <>
          <fieldset>
            <legend>
              {cannotTell ? "Please say why." : "You are going against the model. Why?"}
            </legend>
            {REASONS.map(([key, text]) => (
              <label key={key} className="choice">
                <input
                  type="radio"
                  name="reason"
                  checked={reason === key}
                  onChange={() => {
                    setReason(key);
                    setMessage("");
                  }}
                />
                {text}
              </label>
            ))}
          </fieldset>
          {reason === "other" && (
            <label className="field">
              Your note
              <textarea rows={3} maxLength={2000} value={note} onChange={(e) => setNote(e.target.value)} />
            </label>
          )}
        </>
      ) : (
        <p>If you choose {other}, we ask for a short reason.</p>
      )}
      <Button large busy={work.busy && "Saving…"} onClick={record}>
        Record my decision
      </Button>
      <p role="status" className="message">
        {work.error ?? message}
      </p>
    </>
  );
}
