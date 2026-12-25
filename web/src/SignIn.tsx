import { type FormEvent, useRef, useState } from "react";
import { ApiError } from "./api";
import { Icon } from "./icons";
import { Button, useTitle } from "./ui";

export function SignIn({ enter }: { enter: (key: string) => Promise<void> }) {
  const [key, setKey] = useState("");
  const [shown, setShown] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const field = useRef<HTMLInputElement>(null);
  useTitle("Sign in");

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (busy) return;
    if (!key.trim()) {
      setProblem("Enter your access key first.");
      field.current?.focus();
      return;
    }
    setBusy(true);
    setProblem(null);
    try {
      await enter(key.trim());
    } catch (e) {
      setBusy(false);
      setProblem(
        e instanceof ApiError && e.status !== 401
          ? e.message
          : "This key does not work. Check it and try again.",
      );
      field.current?.focus();
    }
  }

  return (
    <div className="sign-in">
      <header>
        <strong className="brand">XAI-ED</strong>
        <p className="motto">
          The model suggests.
          <br />A person decides.
        </p>
        <p>For early support, never for grading, admission or discipline.</p>
      </header>
      <main>
        <form onSubmit={submit} noValidate>
          <h1>Sign in</h1>
          <p className="muted">
            Your access key opens the area for your role, and only that area. If you came from your
            course page, open XAI-ED there again instead.
          </p>
          <label className="field">
            Access key
            <input
              ref={field}
              type={shown ? "text" : "password"}
              value={key}
              onChange={(e) => setKey(e.target.value)}
              autoComplete="current-password"
              autoCapitalize="none"
              spellCheck={false}
              aria-invalid={problem !== null}
              aria-describedby={problem ? "problem" : undefined}
            />
          </label>
          {problem && (
            <p id="problem" role="alert" className="problem">
              <Icon name="warning" />
              {problem}
            </p>
          )}
          <label className="choice">
            <input type="checkbox" checked={shown} onChange={(e) => setShown(e.target.checked)} />
            Show the key
          </label>
          <Button type="submit" large busy={busy && "Signing in…"}>
            Sign in
          </Button>
          <p className="muted">
            No key, or it does not work? Ask the person who runs XAI-ED at your school.
          </p>
        </form>
      </main>
    </div>
  );
}
