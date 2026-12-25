import {
  type ButtonHTMLAttributes,
  type ReactNode,
  createContext,
  useContext,
  useEffect,
  useState,
} from "react";
import { type ApiError, type Loaded, download, useSend } from "./api";
import { Icon, type IconName } from "./icons";
import type { Me } from "./types";

/** Who is signed in, and whether staff want exact numbers instead of words. */
export const Session = createContext<{ me: Me; exact: boolean } | null>(null);
export function useSession() {
  const session = useContext(Session);
  if (!session) throw new Error("Nobody is signed in.");
  return session;
}

/** Names the page in the browser's tab, tells screen readers that it opened, starts at its top. */
export function useTitle(title: string): void {
  useEffect(() => {
    document.title = `${title} · XAI-ED`;
    const opened = document.getElementById("opened");
    if (opened) opened.textContent = title;
    window.scrollTo(0, 0);
  }, [title]);
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  kind?: "main" | "second" | "quiet";
  icon?: IconName;
  large?: boolean;
  busy?: string | false; // what to say while it works, e.g. "Saving…"
}
export function Button({ kind = "main", icon, large, busy, children, ...rest }: ButtonProps) {
  const names = ["btn", kind === "main" ? "" : kind, large ? "large" : ""].filter(Boolean);
  return (
    <button type="button" className={names.join(" ")} aria-busy={Boolean(busy)} {...rest}>
      {icon && <Icon name={icon} />}
      {busy || children}
    </button>
  );
}

export function Download({
  path,
  name,
  busy = "Preparing…",
  children,
}: {
  path: string;
  name: string;
  busy?: string;
  children: ReactNode;
}) {
  const work = useSend();
  return (
    <>
      <Button
        kind="quiet"
        icon="pdf"
        busy={work.busy && busy}
        onClick={() => work.send(() => download(path, name))}
      >
        {children}
      </Button>
      {work.error && (
        <span role="alert" className="problem">
          {work.error}
        </span>
      )}
    </>
  );
}

export function Notice({
  icon = "info",
  look = "",
  children,
}: {
  icon?: IconName;
  look?: "" | "outline" | "sun";
  children: ReactNode;
}) {
  return (
    <div className={`notice ${look}`}>
      <Icon name={icon} size={22} />
      <div>{children}</div>
    </div>
  );
}

/** What scrolls sideways on its own in a narrow window, also with the keyboard. */
export function Scroll({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={label}>
      {children}
    </div>
  );
}

export function Simulated() {
  const { me } = useSession();
  return me.simulated ? (
    <span className="badge dashed">
      <Icon name="info" size={16} />
      {me.demo ? "Demonstration with simulated students: nothing is saved" : "Simulated students, not real people"}
    </span>
  ) : null;
}

export function State({
  icon,
  title,
  inline,
  page,
  children,
}: {
  icon: IconName;
  title: string;
  inline?: boolean;
  page?: boolean; // it is all there is on the page, so its title is the page's heading
  children: ReactNode;
}) {
  const Title = page ? "h1" : "h2";
  return (
    <div className={inline ? "state inline" : "state"}>
      <Icon name={icon} size={inline ? 28 : 40} />
      <div>
        <Title className="panel-title">{title}</Title>
        {children}
      </div>
    </div>
  );
}

export function Failed({ what, error, retry }: { what: string; error: ApiError; retry: () => void }) {
  const [copied, setCopied] = useState(false);
  const details = `${what} did not load. ${error.message} Status ${error.status}. Request ${error.request ?? "none"}.`;
  return (
    <div role="alert">
      <State icon="retry" title={`${what} did not load`}>
        <p>
          {error.status === 0
            ? "We could not reach the server. Try again in a moment. If it keeps happening, tell the person who runs XAI-ED at your school."
            : error.message}
        </p>
        <div className="row">
          <Button icon="retry" onClick={retry}>
            Try again
          </Button>
          <Button
            kind="second"
            onClick={() => navigator.clipboard.writeText(details).then(() => setCopied(true))}
          >
            {copied ? "Copied" : "Copy details for support"}
          </Button>
        </div>
      </State>
    </div>
  );
}

export function Loading({ what }: { what: string }) {
  return (
    <div className="sheet">
      <p role="status" className="section-title">
        Loading {what}
      </p>
      <div className="ghosts" aria-hidden="true">
        {[0, 1, 2].map((i) => (
          <div key={i}>
            <span className="ghost" />
            <span className="ghost" />
            <span className="ghost" />
          </div>
        ))}
      </div>
    </div>
  );
}

/** Loading, failed or here: the three states of everything that comes from the server. */
export function Wait<T>({
  on,
  what,
  children,
}: {
  on: Loaded<T>;
  what: string; // "the queue"
  children: (data: T) => ReactNode;
}) {
  if (on.data !== null) return children(on.data);
  if (on.error)
    return (
      <Failed
        what={what.charAt(0).toUpperCase() + what.slice(1)}
        error={on.error}
        retry={on.reload}
      />
    );
  return <Loading what={what} />;
}

export function Tabs({ items, at }: { items: [name: string, href: string][]; at: string }) {
  return (
    <nav aria-label="Sections">
      <ul className="tabs">
        {items.map(([name, href]) => (
          <li key={href}>
            <a href={href} aria-current={href === at ? "page" : undefined}>
              {name}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}

/** A horizontal bar with its value beside it; `of` is the longest bar's value. */
export function Bar({
  share,
  of = 1,
  look = "",
  children,
}: {
  share: number;
  of?: number;
  look?: string;
  children: ReactNode;
}) {
  return (
    <div className="bar">
      {share > 0 && <span className={look} style={{ flex: `0 1 ${(78 * share) / of}%` }} />}
      <strong>{children}</strong>
    </div>
  );
}
