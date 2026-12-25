import axe from "axe-core";
import { vi } from "vitest";

export interface Sent {
  method: string;
  path: string; // without /v1 and without what follows the "?"
  query: URLSearchParams;
  key: string | null;
  participant: string | null; // the code of somebody who takes part in the study
  body: unknown;
}
type Answer = unknown | ((sent: Sent) => unknown);

/** An answer other than 200. */
export class Refusal {
  constructor(
    readonly status: number,
    readonly detail: string,
  ) {}
}

/** Stands in for the API: "GET /queue" to its answer. Returns everything that was sent. */
export function serve(answers: Record<string, Answer>): Sent[] {
  const all: Sent[] = [];
  vi.stubGlobal("fetch", async (url: string, options: RequestInit = {}) => {
    const { pathname, searchParams } = new URL(url, "http://school.test");
    const sent: Sent = {
      method: options.method ?? "GET",
      path: pathname.replace(/^\/v1/, ""),
      query: searchParams,
      key: new Headers(options.headers).get("Authorization"),
      participant: new Headers(options.headers).get("X-Participant"),
      body: typeof options.body === "string" ? JSON.parse(options.body) : options.body,
    };
    all.push(sent);
    const known = answers[`${sent.method} ${sent.path}`];
    const answer = typeof known === "function" ? known(sent) : known;
    if (answer === undefined) return Response.json({ detail: "Not Found" }, { status: 404 });
    if (answer instanceof Refusal)
      return Response.json(
        { detail: answer.detail },
        { status: answer.status, headers: { "X-Request-ID": "req-1" } },
      );
    return Response.json(answer);
  });
  return all;
}

/** What a scan for WCAG 2.1 AA finds. Colours need a real browser, so they are not checked here. */
export async function barriers(): Promise<string[]> {
  document.documentElement.lang ||= "en";
  const found = await axe.run(document, {
    runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"],
    rules: { "color-contrast": { enabled: false } },
  });
  return found.violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`);
}
