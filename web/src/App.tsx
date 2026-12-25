import { type ReactNode, Suspense, lazy, useCallback, useEffect, useState } from "react";
import { SignIn } from "./SignIn";
import { ApiError, call, getKey, onlyLook, setKey, whenRefused } from "./api";
import { go, to, useRoute } from "./route";
import { Failed, Loading, Session, Simulated } from "./ui";
import type { Me, Role } from "./types";

// Each area is its own file, so a student's phone never loads the staff's screens.
const Advisor = lazy(() => import("./advisor/Advisor"));
const MyPage = lazy(() => import("./student/MyPage"));
const Equity = lazy(() => import("./equity/Equity"));
const Research = lazy(() => import("./research/Research"));
const Welcome = lazy(() => import("./Welcome"));
const Study = lazy(() => import("./study/Study"));
const FromCourse = lazy(() => import("./FromCourse"));

type Area = "advisor" | "student" | "equity" | "researcher";
export const HOME: Record<Exclude<Role, "admin" | "student">, string[]> = {
  advisor: ["caseload"],
  equity: ["equity", "harm"],
  researcher: ["research", "students"],
};
const WELCOME = ["welcome"];
const AREA: Record<string, Area> = {
  caseload: "advisor",
  students: "advisor",
  objections: "advisor",
  "class-list": "advisor",
  page: "student",
  equity: "equity",
  research: "researcher",
};

/** Taking part in a study needs no key, and a course page brings its own; all else asks for one. */
export function App() {
  const [page, ...rest] = useRoute();
  if (page !== "study" && page !== "from-course") return <WithKey />;
  return (
    <Suspense fallback={<Loading what="the page" />}>
      {page === "study" ? <Study /> : <FromCourse said={rest} />}
    </Suspense>
  );
}

function WithKey() {
  const [me, setMe] = useState<Me | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [refused, setRefused] = useState(false);
  const enter = useCallback(async () => {
    setError(null);
    try {
      const who = await call<Me>("/me");
      onlyLook(who.demo === true);
      setMe(who);
      setRefused(false);
    } catch (e) {
      if (e instanceof ApiError && e.status !== 401) setError(e);
      else setMe(null);
      throw e;
    }
  }, []);
  useEffect(() => {
    whenRefused(() => {
      setMe(null);
      setRefused(true);
      setKey(null);
    });
    enter().catch(() => {});
  }, [enter]);

  if (me) return <SignedIn me={me} leave={() => leave(setMe)} />;
  if (refused)
    return (
      <SignIn
        enter={async (key) => {
          setKey(key);
          await enter();
        }}
      />
    );
  if (error)
    return (
      <main className="sheet">
        <Failed what="XAI-ED" error={error} retry={() => enter().catch(() => {})} />
      </main>
    );
  return <Loading what={getKey() ? "your page" : "XAI-ED"} />;
}

function leave(setMe: (me: null) => void) {
  setKey(null);
  setMe(null);
  window.location.hash = "";
  window.location.reload(); // nothing about anybody stays in memory
}

function SignedIn({ me, leave }: { me: Me; leave: () => void }) {
  const [page = "", ...rest] = useRoute();
  const [exact, setExact] = useState(false);
  const own = me.role === "admin" ? HOME.advisor : me.role === "student" ? [] : HOME[me.role];
  const home = me.demo ? WELCOME : own; // visitors of a demonstration have never seen it
  const welcome = page === "welcome" && me.role !== "student";
  const asked = AREA[page];
  const allowed =
    me.role === "student" ? "student" : me.role === "admin" || asked === me.role || (me.role === "advisor" && asked === "student");
  const area: Area | undefined = me.role === "student" ? "student" : allowed ? asked : undefined;
  useEffect(() => {
    if (!area && !welcome) go(...home);
  }, [area, home, welcome]);
  if (!area && !welcome) return null;
  const frame = { page, rest, tools: <Tools me={me} leave={leave} area={area} /> };
  return (
    <Session.Provider value={{ me, exact }}>
      <Suspense fallback={<Loading what="the page" />}>
        {welcome && <Welcome tools={frame.tools} />}
        {area === "advisor" && <Advisor {...frame} setExact={setExact} />}
        {area === "student" && (
          <MyPage id={me.role === "student" ? me.student_id : (rest[0] ?? null)} leave={leave} />
        )}
        {area === "equity" && <Equity {...frame} />}
        {area === "researcher" && <Research {...frame} />}
      </Suspense>
    </Session.Provider>
  );
}

/** Sign out, what this is, and for an administrator the way to the other areas. */
function Tools({ me, leave, area }: { me: Me; leave: () => void; area: Area | undefined }) {
  return (
    <>
      {area && (
        <a className="link" href={to(...WELCOME)}>
          What is this?
        </a>
      )}
      {area && me.role === "admin" && (
        <label className="row">
          Area
          <select
            className="select"
            style={{ width: "auto" }}
            value={area}
            onChange={(e) => go(...HOME[e.target.value as keyof typeof HOME])}
          >
            <option value="advisor">Advisor</option>
            <option value="equity">Equity</option>
            <option value="researcher">Research</option>
          </select>
        </label>
      )}
      {me.key_needed && (
        <button type="button" className="link" onClick={leave}>
          Sign out
        </button>
      )}
    </>
  );
}

export interface Frame {
  page: string;
  rest: string[];
  tools: ReactNode;
}

/** The bar at the top of every staff page. */
export function Top({
  nav,
  at,
  children,
}: {
  nav: [name: string, ...parts: string[]][];
  at: string;
  children: ReactNode;
}) {
  return (
    <header className="top">
      <button
        type="button"
        className="btn skip"
        onClick={() => document.querySelector<HTMLElement>("main")?.focus()}
      >
        Skip to the content
      </button>
      <strong className="brand">XAI-ED</strong>
      {nav.length > 0 && (
        <nav aria-label="Main">
          {nav.map(([name, ...parts]) => (
            <a key={name} href={to(...parts)} aria-current={parts[0] === at ? "page" : undefined}>
              {name}
            </a>
          ))}
        </nav>
      )}
      <Simulated />
      <div className="tools">{children}</div>
    </header>
  );
}
