import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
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
    expect(screen.queryByText(/nothing is saved/)).toBeNull();
    unmount();
    serve({ ...school, "GET /me": me("advisor", { demo: true }) });
    const shown = render(<App />);
    expect(await screen.findByText(/Demonstration with simulated students: nothing is saved/)).toBeTruthy();
    shown.unmount();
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

describe("from a course page", () => {
  it("opens with the ticket it was given, once, and leaves no trace of it", async () => {
    window.location.hash = "#/from-course/ticket-1";
    const sent = serve({ "POST /lti/session": { key: "visit" }, "GET /me": me("equity"), "GET /equity": {} });
    render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
    await waitFor(() => expect(window.location.hash).toBe("#/equity/harm"));
    const asked = sent.filter((s) => s.path === "/lti/session").map((s) => s.body);
    expect(asked).toEqual([{ ticket: "ticket-1" }]);
    expect(sent.find((s) => s.path === "/me")?.key).toBe("Bearer visit");
  });

  it.each([
    ["problem/unknown_person", "We do not know you here"],
    ["problem/setup", "XAI-ED is not set up for your course page yet"],
    ["problem/anything", "XAI-ED could not be opened"],
    ["used-ticket", "This link has been used"],
  ])("says what went wrong: %s", async (address, title) => {
    window.location.hash = `#/from-course/${address}`;
    serve({ "POST /lti/session": new Refusal(404, "This link has been used or is too old.") });
    render(<App />);
    await screen.findByText(title);
    expect(await barriers()).toEqual([]);
  });
});
