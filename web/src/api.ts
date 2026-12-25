import { useCallback, useEffect, useRef, useState } from "react";

// The key is kept for this tab only and sent in a header, never in an address.
const KEY = "xai-ed-key";
let onRefused: () => void = () => {};
// In a demonstration nothing that a visitor types or chooses leaves the browser, except to try a
// plan. The server refuses it as well.
let demo = false;
const DEMO_NOTE = "This is a demonstration: nothing you enter is sent or saved.";
export function onlyLook(yes: boolean): void {
  demo = yes;
}

export function getKey(): string | null {
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null; // a page shown inside another one may not be allowed to keep anything
  }
}
export function setKey(key: string | null): void {
  if (key) sessionStorage.setItem(KEY, key);
  else sessionStorage.removeItem(KEY);
}
/** What to do when the server no longer accepts the key (revoked, or never valid). */
export function whenRefused(then: () => void): void {
  onRefused = then;
}

export class ApiError extends Error {
  constructor(
    readonly status: number, // 0 when the server could not be reached
    message: string,
    readonly request: string | null = null,
  ) {
    super(message);
  }
}

interface Options {
  method?: "GET" | "POST";
  json?: unknown;
  body?: BodyInit;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

async function send(
  path: string,
  { method, json, body, headers: more, signal }: Options = {},
): Promise<Response> {
  method ??= json === undefined && body === undefined ? "GET" : "POST";
  if (demo && method !== "GET" && !path.endsWith("/what-if")) throw new ApiError(403, DEMO_NOTE);
  const headers: Record<string, string> = { ...more };
  const key = getKey();
  if (key) headers.Authorization = `Bearer ${key}`;
  if (json !== undefined) headers["Content-Type"] = "application/json";
  let answer: Response;
  try {
    answer = await fetch(`/v1${path}`, {
      method,
      headers,
      body: json === undefined ? body : JSON.stringify(json),
      signal,
    });
  } catch (e) {
    if (signal?.aborted) throw e;
    throw new ApiError(0, "The server could not be reached.");
  }
  if (answer.ok) return answer;
  if (answer.status === 401) onRefused();
  const said = await answer.json().catch(() => null);
  const detail = typeof said?.detail === "string" ? said.detail : "Something went wrong.";
  throw new ApiError(answer.status, detail, answer.headers.get("X-Request-ID"));
}

export async function call<T>(path: string, options?: Options): Promise<T> {
  return (await send(path, options)).json();
}

/** Fetch a file with the key in the header (a plain link could not send it) and save it. */
export async function download(path: string, name: string): Promise<void> {
  saveAs(await (await send(path)).blob(), name);
}
export function saveAs(content: Blob, name: string): void {
  const url = URL.createObjectURL(content);
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export interface Loaded<T> {
  data: T | null;
  error: ApiError | null;
  reload: () => void;
}

/** The answer to a GET. Another path starts afresh; `reload` keeps the old answer meanwhile. */
export function useApi<T>(path: string | null): Loaded<T> {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: ApiError | null }>(
    { path, data: null, error: null },
  );
  const [turn, setTurn] = useState(0);
  useEffect(() => {
    if (path === null) return;
    const stop = new AbortController();
    call<T>(path, { signal: stop.signal }).then(
      (data) => !stop.signal.aborted && setState({ path, data, error: null }),
      (e: unknown) => {
        if (stop.signal.aborted) return;
        const error = e instanceof ApiError ? e : new ApiError(0, String(e));
        setState((old) => ({ path, data: old.path === path ? old.data : null, error }));
      },
    );
    return () => stop.abort();
  }, [path, turn]);
  const reload = useCallback(() => {
    setState((old) => ({ ...old, error: null }));
    setTurn((t) => t + 1);
  }, []);
  return state.path === path ? { ...state, reload } : { data: null, error: null, reload };
}

/** Send something once at a time; `busy` while it is on its way, `error` when it failed. */
export function useSend(): {
  busy: boolean;
  error: string | null;
  send: (work: () => Promise<void>) => Promise<void>;
} {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const running = useRef(false);
  const send = useCallback(async (work: () => Promise<void>) => {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Something went wrong.");
    } finally {
      running.current = false;
      setBusy(false);
    }
  }, []);
  return { busy, error, send };
}
