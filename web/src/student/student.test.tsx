import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { App } from "../App";
import { contest, me, page } from "../test/data";
import { Refusal, type Sent, barriers, serve } from "../test/server";

const answer = { at: "2026-12-24T10:00:00+00:00", by: "Ana", outcome: "talk", note: "Let us talk." };
function open(more = {}): Sent[] {
  const sent = serve({
    "GET /me": me("student", { student_id: "S1", models: undefined }),
    "GET /students/S1/page": page(),
    ...more,
  });
  render(<App />);
  return sent;
}

describe("my page", () => {
  it("speaks of steps, never of risk, a score, or the staff's tools", async () => {
    open();
    expect(await screen.findByText(/raise your study time/)).toBeTruthy();
    const said = document.body.textContent ?? "";
    expect(said).not.toMatch(/\brisk|probab|\bscore|\brank|likely|chance|the model|S1\b/i);
    expect(screen.queryByRole("link")).toBeNull();
    expect(await barriers()).toEqual([]);
  });

  it("changes language, asks the server for it and remembers it", async () => {
    const sent = open();
    fireEvent.change(await screen.findByLabelText("Language"), { target: { value: "es" } });
    expect(await screen.findByLabelText("Idioma")).toBeTruthy();
    expect(document.documentElement.lang).toBe("es");
    expect(sent.at(-1)?.query.get("language")).toBe("es");
    expect(localStorage.length).toBe(1); // the language, and nothing about the student
  });

  it("says that a value was not recorded instead of showing none", async () => {
    open();
    expect(await screen.findByText(/^Attendance: /)).toBeTruthy();
    expect(document.body.textContent).not.toContain("NaN");
  });

  it("sends what does not fit, and only then says so", async () => {
    let told = false;
    const sent = open({
      "GET /students/S1/page": () => page({ contests: told ? [contest("S1")] : [] }),
      "POST /students/S1/contest": () => {
        told = true;
        return contest("S1");
      },
    });
    const send = await screen.findByRole("button", { name: "Send to my advisor" });
    fireEvent.click(send);
    expect(screen.getByRole("alert").textContent).toBe("Write a few words first.");
    fireEvent.change(screen.getByLabelText("What does not fit?"), {
      target: { value: "I study offline." },
    });
    expect(screen.queryByText("Your message is with your advisor.")).toBeNull();
    fireEvent.click(send);
    expect(await screen.findByText("Your message is with your advisor.")).toBeTruthy();
    expect(sent.find((s) => s.method === "POST")?.body).toEqual({ note: "I study offline." });
  });

  it("keeps what was written when it could not be sent", async () => {
    open({ "POST /students/S1/contest": new Refusal(503, "Try again in a minute.") });
    const box = await screen.findByLabelText<HTMLTextAreaElement>("What does not fit?");
    fireEvent.change(box, { target: { value: "I study offline." } });
    fireEvent.click(screen.getByRole("button", { name: "Send to my advisor" }));
    expect(await screen.findByText("Try again in a minute.")).toBeTruthy();
    expect(box.value).toBe("I study offline.");
  });

  it("shows the advisor's answer first", async () => {
    open({ "GET /students/S1/page": page({ contests: [contest("S1", { answer })] }) });
    expect(await screen.findByText("Let us talk.")).toBeTruthy();
    expect(screen.getAllByRole("status").some((s) => s.textContent?.includes("Ana"))).toBe(true);
    expect(await barriers()).toEqual([]);
  });

  it("can be seen by an advisor, who cannot write in the student's place", async () => {
    window.location.hash = "#/page/S1";
    open({ "GET /me": me("advisor") });
    const send = await screen.findByRole<HTMLButtonElement>("button", { name: "Send to my advisor" });
    expect(send.disabled).toBe(true);
    await waitFor(() => expect(screen.getByText(/Only the student can write here/)).toBeTruthy());
  });
});
