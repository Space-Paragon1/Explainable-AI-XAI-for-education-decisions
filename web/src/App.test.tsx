import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { App } from "./App";
import { contest, me, page, row, student } from "./test/data";
import { Refusal, type Sent, barriers, serve } from "./test/server";
import type { Me } from "./types";

const school = {
  "GET /queue": [row("S1"), row("S2")],
  "GET /contests": [contest("S2")],
  "GET /students/S1": student("S1"),
  "GET /students/S1/page": page(),
};
/** A school where one key works, and `who` is behind it. */
const locked = (who: Me, more = {}) => ({
  "GET /me": (sent: Sent) => (sent.key === "Bearer right" ? who : new Refusal(401, "No key.")),
  ...school,
  ...more,
});
async function signIn(key: string) {
  fireEvent.change(await screen.findByLabelText("Access key"), { target: { value: key } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

describe("signing in", () => {
  it("asks for a key, says when it is wrong, and opens the area of the role", async () => {
    const sent = serve(locked(me("advisor")));
    render(<App />);
    expect(await barriersOnce("Sign in")).toEqual([]);
    await signIn("");
    expect((await screen.findByRole("alert")).textContent).toContain("Enter your access key");
    await signIn("wrong");
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("does not work"));
    expect(document.activeElement).toBe(screen.getByLabelText("Access key"));
    await signIn("right");
    expect(await screen.findByText(/fit in today/)).toBeTruthy();
    // The key travels in a header: an address ends up in logs and histories
    expect(sent.some((s) => s.key === "Bearer right")).toBe(true);
    expect(JSON.stringify(sent.map((s) => [s.path, [...s.query]]))).not.toContain("right");
    expect(window.location.href).not.toContain("right");
  });

  it("goes back to the door when a key is revoked", async () => {
    sessionStorage.setItem("xai-ed-key", "right");
    let revoked = false;
    const no = new Refusal(401, "No key.");
    serve(
      locked(me("advisor"), {
        "GET /students/S1": () => (revoked ? no : student("S1")),
        "GET /students/S2": () => (revoked ? no : student("S2")),
      }),
    );
    render(<App />);
    await screen.findByRole("heading", { level: 1, name: /S1/ });
    revoked = true;
    fireEvent.click(screen.getByRole("button", { name: /S2/ }));
    expect(await screen.findByLabelText("Access key")).toBeTruthy();
    expect(sessionStorage.getItem("xai-ed-key")).toBeNull();
    expect(screen.queryByText(/S1/)).toBeNull();
  });

  it("says so when the server is away, and tries again", async () => {
    let up = false;
    serve({ ...school, "GET /me": () => (up ? me("advisor") : new Refusal(503, "Starting up.")) });
    render(<App />);
    expect(await screen.findByText(/Starting up/)).toBeTruthy();
    up = true;
    fireEvent.click(screen.getByRole("button", { name: /again/i }));
    expect(await screen.findByText(/fit in today/)).toBeTruthy();
  });
});

describe("who sees what", () => {
  it("shows a student their own page, whatever address they type", async () => {
    window.location.hash = "#/caseload/S2";
    const sent = serve({ ...school, "GET /me": me("student", { student_id: "S1" }) });
    render(<App />);
    expect(await screen.findByText("How your course is going")).toBeTruthy();
    expect(new Set(sent.map((s) => s.path))).toEqual(new Set(["/me", "/students/S1/page"]));
  });

  it("sends staff who open another role's address to their own area", async () => {
    window.location.hash = "#/research/model";
    const sent = serve({ ...school, "GET /me": me("advisor") });
    render(<App />);
    expect(await screen.findByText(/fit in today/)).toBeTruthy();
    expect(sent.some((s) => s.path.startsWith("/models"))).toBe(false);
  });

  it("lets only the administrator change area", async () => {
    serve({ ...school, "GET /me": me("admin") });
    const { unmount } = render(<App />);
    expect(await screen.findByLabelText("Area")).toBeTruthy();
    unmount();
    serve({ ...school, "GET /me": me("advisor") });
    render(<App />);
    await screen.findByText(/fit in today/);
    expect(screen.queryByLabelText("Area")).toBeNull();
  });

  it("says that the students are simulated, and stops saying it when they are not", async () => {
    serve({ ...school, "GET /me": me("advisor") });
    const { unmount } = render(<App />);
    expect(await screen.findByText(/Simulated students/)).toBeTruthy();
    unmount();
    serve({ ...school, "GET /me": me("advisor", { simulated: false }) });
    render(<App />);
    await screen.findByText(/fit in today/);
    expect(screen.queryByText(/Simulated students/)).toBeNull();
  });
});

async function barriersOnce(title: string) {
  await screen.findByRole("heading", { name: title });
  return barriers();
}
