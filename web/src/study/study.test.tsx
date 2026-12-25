import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { App } from "../App";
import { Refusal, type Sent, barriers, serve } from "../test/server";
import type { CaseTurn, Software, StudyAbout, StudyEnd } from "../types";

const about: StudyAbout = {
  title: "Do explanations help?",
  who: "Ana, a university",
  contact: "ana@example.org",
  complaints: "the ethics office",
  approval: "REF-1",
  minutes: 30,
  pay: "10 euros",
  open: true,
  preview: false,
  cases: 24,
  threshold: 0.82,
  share_in_need: 0.5,
};
const first: CaseTurn = {
  stage: "case",
  step: "c05/first",
  preview: false,
  number: 3,
  of: 24,
  record: [
    { feature: "avg_quiz_score", value: 62, typical: 70.5 },
    { feature: "attendance_rate", value: 0.55, typical: 0.75 },
  ],
  first: null,
  software: null,
};
const says = (more: Partial<Software> & Pick<Software, "shows">): CaseTurn => ({
  ...first,
  step: "c05/final",
  first: { support: false, sure: 65 },
  software: { at_risk: 0.44, suggests_support: true, ...more },
});
const end: StudyEnd = {
  stage: "done",
  preview: false,
  of: 24,
  stopped: false,
  saw: "the estimate alone",
  software_wrong: 8,
  cases: [
    { number: 1, needed_support: true, software: false, first: true, final: false },
    { number: 2, needed_support: false, software: false, first: false, final: false },
  ],
  contact: "ana@example.org",
  completion_code: "THANKS",
};
const reasons = [
  { feature: "avg_quiz_score" as const, effect: -0.9, margin: 0.2 },
  { feature: "attendance_rate" as const, effect: 0.3, margin: 0.5 },
];

function open(more = {}, code: string | null = "code-1"): Sent[] {
  if (code) sessionStorage.setItem("xai-ed-study", code);
  window.location.hash = "#/study";
  const sent = serve({ "GET /study": about, "GET /study/now": first, ...more });
  render(<App />);
  return sent;
}
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const answers = (sent: Sent[]) => sent.filter((s) => s.path === "/study/answer").map((s) => s.body);
const sure = (v: number) =>
  fireEvent.change(screen.getByRole("slider"), { target: { value: String(v) } });

beforeEach(() => sessionStorage.clear());

describe("before the study", () => {
  it("stores nothing until somebody has agreed and answered, and never asks who they are", async () => {
    const sent = open({ "POST /study/join": { code: "new" } }, null);
    await screen.findByRole("heading", { name: about.title });
    expect(await barriers()).toEqual([]);
    click("Agree and go on");
    expect(screen.getByRole("status").textContent).toBe("Tick the box first, if you agree.");
    fireEvent.click(screen.getByRole("checkbox"));
    click("Agree and go on");
    click("Go on");
    expect(screen.getByRole("status").textContent).toBe("Answer all three questions first.");
    expect(await barriers()).toEqual([]);
    for (const name of ["3 to 10 years", "Tutor", "College"])
      fireEvent.click(screen.getByRole("radio", { name }));
    click("Go on");
    expect(await barriers()).toEqual([]);
    expect(screen.getByText(/below 82%/).textContent).toContain("about 50% of the students");
    expect(sent.map((s) => s.path)).toEqual(["/study"]);
    click("Begin");
    await screen.findByRole("heading", { name: "Student 3 of 24" });
    const [joined, now] = sent.slice(1);
    expect(joined?.body).toEqual({
      agreed: true,
      experience: "3_to_10",
      work: "tutor",
      institution: "college",
    });
    expect(now?.participant).toBe("new");
    expect(sent.every((s) => s.path !== "/me")).toBe(true); // no key, and no sign-in page
  });

  it("says so when the study is closed, or only a preview", async () => {
    open({ "GET /study": { ...about, open: false } }, null);
    await screen.findByText("This study is closed");
    expect(await barriers()).toEqual([]);
    cleanup();
    open({ "GET /study": { ...about, preview: true, approval: "" } }, null);
    await screen.findByText("Preview.");
  });
});

describe("a case", () => {
  it("chooses nothing beforehand, and shows no software before the first answer", async () => {
    const sent = open({ "POST /study/answer": says({ shows: "none" }) });
    await screen.findByRole("heading", { name: "Student 3 of 24" });
    expect(await barriers()).toEqual([]);
    expect(screen.queryByText("What the software says")).toBeNull();
    for (const name of ["Yes", "No"])
      expect(screen.getByRole("button", { name }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("slider").getAttribute("aria-valuetext")).toBe("Not set yet");
    click("Save and see the software");
    expect(screen.getByRole("status").textContent).toBe("Choose Yes or No first.");
    click("No");
    click("Save and see the software");
    expect(screen.getByRole("status").textContent).toBe("Say how sure you are first.");
    expect(answers(sent)).toEqual([]);
    sure(65);
    click("Save and see the software");
    await screen.findByText("What the software says");
    expect(answers(sent)).toEqual([{ step: "c05/first", support: false, sure: 65 }]);
    // The second decision starts with nothing chosen either, or the first would count twice
    expect(screen.getByText(/You said No, 65% sure/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "No" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("slider").getAttribute("aria-valuetext")).toBe("Not set yet");
  });

  it("takes the middle of the slider as an answer once it is touched", async () => {
    const sent = open({ "POST /study/answer": says({ shows: "none" }) });
    await screen.findByRole("slider");
    click("Yes");
    fireEvent.keyUp(screen.getByRole("slider"), { key: "Tab" }); // passing through is not an answer
    click("Save and see the software");
    expect(answers(sent)).toEqual([]);
    fireEvent.pointerUp(screen.getByRole("slider"));
    click("Save and see the software");
    await waitFor(() => expect(answers(sent)).toEqual([{ step: "c05/first", support: true, sure: 50 }]));
  });

  it.each([
    [says({ shows: "none" }), [], ["What counted", "could change", "Why"]],
    [
      says({ shows: "bars", reasons: reasons.map(({ margin: _, ...r }) => r) }),
      ["What counted, and how much", "−0.90"],
      ["could change", "thin line", "±"],
    ],
    [says({ shows: "ranges", reasons }), ["What counted, and how much", "thin line", "± 0.20"], []],
    [
      says({
        shows: "plans",
        plans: [{ changes: { study_time_min: { from: 60, to: 200 } }, effort: 9, plausible: true }],
      }),
      ["What this student could change", "Way 1"],
      ["What counted"],
    ],
    [says({ shows: "sentences", sentences: ["It is lower because of X."] }), ["It is lower"], ["What counted"]],
  ])("shows the explanation of its condition, and no other: %#", async (turn, there, missing) => {
    open({ "GET /study/now": turn });
    await screen.findByText("What the software says");
    const page = document.body.textContent ?? "";
    expect(page).toContain("56% chance of mastering the course. It suggests support.");
    for (const text of there) expect(page).toContain(text);
    for (const text of missing) expect(page).not.toContain(text);
    expect(await barriers()).toEqual([]);
  });

  it("says why there is no plan", async () => {
    open({ "GET /study/now": says({ shows: "plans", plans: [], suggests_support: false }) });
    await screen.findByText(/does not suggest support, so it looks for no changes/);
  });

  it("goes to where the person is when a step was answered already", async () => {
    let asked = 0;
    open({
      "GET /study/now": () => (asked++ ? says({ shows: "none" }) : first),
      "POST /study/answer": new Refusal(409, "This has already been answered."),
    });
    await screen.findByRole("slider");
    click("Yes");
    sure(20);
    click("Save and see the software");
    await screen.findByText("What the software says");
  });

  it("keeps the answer on the page when it could not be saved", async () => {
    open({ "POST /study/answer": new Refusal(500, "Something went wrong.") });
    await screen.findByRole("slider");
    click("Yes");
    sure(20);
    click("Save and see the software");
    await screen.findByText("Something went wrong.");
    expect(screen.getByRole("button", { name: "Yes" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("20%")).toBeTruthy();
  });
});

describe("the rest", () => {
  it("asks whether the page is read, and says which answer it wants", async () => {
    const turn = { stage: "check", step: "check/0", choose: false, preview: false, of: 24 };
    const sent = open({ "GET /study/now": turn, "POST /study/answer": first });
    await screen.findByText(/Please choose/);
    expect(await barriers()).toEqual([]);
    click("Go on");
    expect(screen.getByRole("status").textContent).toBe("Choose an answer first.");
    click("No");
    click("Go on");
    await screen.findByRole("heading", { name: "Student 3 of 24" });
    expect(answers(sent)).toEqual([{ step: "check/0", support: false }]);
  });

  it("asks every question once", async () => {
    const turn = {
      stage: "questions",
      step: "questions",
      preview: false,
      of: 24,
      questions: ["I understood it.", "It was quick."],
      scale: ["Disagree", "Neutral", "Agree"],
    };
    const sent = open({ "GET /study/now": turn, "POST /study/answer": end });
    const group = async (name: string) => within(await screen.findByRole("group", { name }));
    fireEvent.click((await group("I understood it.")).getByRole("radio", { name: "Agree" }));
    expect(await barriers()).toEqual([]);
    click("Finish");
    expect(screen.getByRole("status").textContent).toBe("Question 2 has no answer yet.");
    fireEvent.click((await group("It was quick.")).getByRole("radio", { name: "Disagree" }));
    click("Finish");
    await screen.findByRole("heading", { name: "Thank you" });
    expect(answers(sent)).toEqual([{ step: "questions", answers: [3, 1] }]);
  });

  it("lets people stop with one more click, and tells them what they are owed", async () => {
    const sent = open({ "POST /study/stop": { ...end, stopped: true } });
    await screen.findByRole("slider");
    click("Stop taking part");
    const box = screen.getByRole("heading", { name: "Do you want to stop?" });
    expect(document.activeElement).toBe(box);
    expect(screen.getByText(/paid all the same: 10 euros/)).toBeTruthy();
    expect(await barriers()).toEqual([]);
    click("Go on");
    expect(screen.queryByText("Do you want to stop?")).toBeNull();
    click("Stop taking part");
    click("Stop now");
    await screen.findByText(/Your answers are left out/);
    expect(sent.at(-1)?.path).toBe("/study/stop");
  });

  it("tells everybody at the end what was true, and forgets them", async () => {
    open({ "GET /study/now": end });
    await screen.findByText(/right about 16 of the 24 students and wrong about 8/);
    expect(await barriers()).toEqual([]);
    expect(screen.getByText("THANKS")).toBeTruthy();
    expect(screen.getByRole("heading", { name: /you were right about 1 of 2 students/ })).toBeTruthy();
    expect(screen.getByText(/No \(wrong\)/)).toBeTruthy();
    click("Close this visit");
    expect(sessionStorage.getItem("xai-ed-study")).toBeNull();
  });

  it("starts again when the visit is not known any more", async () => {
    open({ "GET /study/now": new Refusal(404, "This visit is not known here.") });
    await screen.findByText("This visit has ended");
    expect(await barriers()).toEqual([]);
    click("Start again");
    await screen.findByRole("heading", { name: about.title });
  });
});
