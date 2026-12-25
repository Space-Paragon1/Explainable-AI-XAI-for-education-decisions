import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { App } from "../App";
import { contest, decision, me, row, student } from "../test/data";
import { Refusal, type Sent, barriers, serve } from "../test/server";

const answers = (more = {}) => ({
  "GET /me": me("advisor"),
  "GET /contests": [],
  "GET /queue": [row("S1"), row("S2", { model_cannot_tell: true, effort: null })],
  "GET /students/S1": student("S1"),
  "GET /students/S2": student("S2", {
    prediction: {
      ...student("S2").prediction,
      conformal: { level: 0.9, refer_to_human: true, refer_band: [0.63, 0.91] },
    },
    advice: { options: [], holds: false, support: [], after_support: null },
  }),
  ...more,
});
async function open(at: string, more = {}): Promise<Sent[]> {
  window.location.hash = at;
  const sent = serve(answers(more));
  render(<App />);
  return sent;
}
const panel = async () => within(await screen.findByRole("complementary", { name: "Your decision" }));
const decided = (sent: Sent[]) => sent.filter((s) => s.path === "/decisions").map((s) => s.body);

describe("the decision", () => {
  it("is never chosen beforehand, and is a person's", async () => {
    const sent = await open("#/caseload");
    const p = await panel();
    for (const name of ["Yes", "No"])
      expect(p.getByRole("button", { name }).getAttribute("aria-pressed")).toBe("false");
    expect(p.getByText(/You decide/)).toBeTruthy();
    fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
    expect(p.getByRole("status").textContent).toBe("Choose Yes or No first.");
    expect(decided(sent)).toEqual([]);
  });

  it("goes with the model without a reason, and against it only with one", async () => {
    const made = (s: Sent) => decision((s.body as { support: boolean }).support);
    const sent = await open("#/caseload", { "POST /decisions": made });
    const p = await panel();
    fireEvent.click(p.getByRole("button", { name: "No" }));
    fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
    expect(p.getByRole("status").textContent).toBe("Choose a reason first.");
    fireEvent.click(p.getByLabelText("Another reason"));
    fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
    expect(p.getByRole("status").textContent).toBe("Write a short note first.");
    expect(decided(sent)).toEqual([]);
    fireEvent.click(p.getByLabelText("I have talked to the student"));
    fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
    const done = await p.findByRole("heading", { name: "S1 does not get support for now." });
    expect(document.activeElement).toBe(done);
    fireEvent.click(p.getByRole("button", { name: "Change my decision" }));
    fireEvent.click(p.getByRole("button", { name: "Yes" }));
    fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
    await p.findByRole("heading", { name: "S1 gets support." });
    const same = { student_id: "S1", model: "ebm", note: "" };
    expect(decided(sent)).toEqual([
      { ...same, support: false, reason: "talked_to_student" },
      { ...same, support: true, reason: null }, // an earlier reason does not linger
    ]);
  });

  it("is not shown as recorded when the server refuses it", async () => {
    await open("#/caseload", { "POST /decisions": new Refusal(422, "Unknown student.") });
    const p = await panel();
    fireEvent.click(p.getByRole("button", { name: "Yes" }));
    fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
    expect(await p.findByText("Unknown student.")).toBeTruthy();
    expect(p.queryByText("Your decision is recorded.")).toBeNull();
  });

  it("is asked without a suggestion when the model cannot tell", async () => {
    await open("#/caseload/S2");
    expect(await screen.findByText("The model cannot tell. Ask a person.")).toBeTruthy();
    expect((await panel()).getByText(/makes no suggestion/)).toBeTruthy();
    expect(screen.queryByText(/The model suggests support/)).toBeNull();
  });
});

describe("the caseload", () => {
  it("shows words first and numbers when asked", async () => {
    await open("#/caseload");
    expect(await screen.findByRole("heading", { name: "S1 is very likely to miss mastery" })).toBeTruthy();
    expect(document.body.textContent).not.toContain("93%");
    fireEvent.click(screen.getByRole("switch", { name: /Exact numbers/ }));
    await waitFor(() => expect(document.body.textContent).toContain("93%"));
  });

  it("asks the server for the other order", async () => {
    const sent = await open("#/caseload");
    fireEvent.click(await screen.findByRole("button", { name: "Easiest to reach first" }));
    await waitFor(() =>
      expect(sent.filter((s) => s.path === "/queue").at(-1)?.query.get("order")).toBe("reach"),
    );
  });

  it("has something to say when nobody is waiting", async () => {
    await open("#/caseload", { "GET /queue": [] });
    expect(await screen.findByRole("heading", { level: 1, name: "No one is waiting" })).toBeTruthy();
  });
});

describe("an objection", () => {
  const waiting = { "GET /contests": [contest("S1")] };
  it("shows the student's words and needs an outcome and a message", async () => {
    const sent = await open("#/objections", {
      ...waiting,
      "POST /contests/c1/answer": contest("S1"),
    });
    expect(await screen.findByText("I study offline.")).toBeTruthy();
    const send = screen.getByRole("button", { name: "Send my answer" });
    fireEvent.click(send);
    expect(screen.getByText("Choose what happens next first.")).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Let us talk about it"));
    fireEvent.click(send);
    expect(screen.getByText("Write a message to the student first.")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Message to the student"), {
      target: { value: "Come and see me." },
    });
    fireEvent.click(send);
    await waitFor(() => expect(sent.find((s) => s.method === "POST")?.body).toEqual({
      outcome: "talk",
      note: "Come and see me.",
    }));
  });
});

describe("another plan", () => {
  it("is tried on the server and saved nowhere", async () => {
    const sent = await open("#/students/S1", {
      "POST /students/S1/what-if": (s: Sent) => ({
        enough: Object.keys((s.body as { changes: object }).changes).length > 0,
        at_risk_probability: 0.9,
        decision_threshold: 0.82,
        refer_to_human: false,
        record: {},
      }),
    });
    expect(await screen.findByText("This is where the plan starts.")).toBeTruthy();
    fireEvent.change(screen.getByRole("slider", { name: "Study time" }), { target: { value: 140 } });
    expect(await screen.findByText("This would be enough.")).toBeTruthy();
    const posts = sent.filter((s) => s.method === "POST");
    expect(new Set(posts.map((s) => s.path))).toEqual(new Set(["/students/S1/what-if"]));
    expect(posts.at(-1)?.body).toEqual({
      model: "ebm",
      changes: { study_time_min: 140 },
      with_support: true,
    });
  });
});

it("in a demonstration nothing leaves the browser", async () => {
  const demo = { "GET /me": me("advisor", { demo: true }) };
  const sent = await open("#/caseload", { ...demo, "POST /decisions": decision(true) });
  const p = await panel();
  fireEvent.click(p.getByRole("button", { name: "Yes" }));
  fireEvent.click(p.getByRole("button", { name: "Record my decision" }));
  expect(await p.findByText(/nothing you enter is sent or saved/)).toBeTruthy();
  expect(screen.queryByRole("button", { name: /Upload class list/ })).toBeNull();
  window.location.hash = "#/class-list";
  fireEvent.change(await screen.findByLabelText("Choose a file"), {
    target: { files: [new File(["student_id\nA1"], "class.csv", { type: "text/csv" })] },
  });
  expect(await screen.findByText(/nothing you enter is sent or saved/)).toBeTruthy();
  expect(sent.filter((s) => s.method !== "GET")).toEqual([]);
});

it("a class list shows what could not be used", async () => {
  await open("#/class-list", {
    "POST /batch/csv": {
      predictions: [{ student_id: "A1", flagged_at_risk: true, at_risk_probability: 0.95 }],
      problems: [{ line: 3, column: "avg_quiz_score", problem: "not a number" }],
      n_rows: 2,
      ignored_columns: [],
    },
  });
  fireEvent.change(await screen.findByLabelText("Choose a file"), {
    target: { files: [new File(["student_id\nA1"], "class.csv", { type: "text/csv" })] },
  });
  expect(await screen.findByText(/Line 3, avg_quiz_score: not a number/)).toBeTruthy();
  expect(screen.getByRole("heading", { name: /suggests support for 1 of 1 student/ })).toBeTruthy();
});

it.each([
  ["#/caseload", /Then, with that support/],
  ["#/caseload/S2", /The model cannot tell. Ask/],
  ["#/students", /S1/],
  ["#/students/S1", /Try another plan|Move the sliders/],
  ["#/objections", /No objections to answer/],
  ["#/class-list", /Upload a class list/],
])("%s has no barriers", async (at, text) => {
  await open(at);
  await screen.findAllByText(text);
  expect(await barriers()).toEqual([]);
});
