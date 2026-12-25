import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { App } from "./App";
import { me, page, row, student } from "./test/data";
import { barriers, serve } from "./test/server";
import type { Me, Role } from "./types";

const school = {
  "GET /queue": [row("S1")],
  "GET /contests": [],
  "GET /students/S1": student("S1"),
  "GET /students/S1/page": page(),
  "GET /equity": { models: {} },
};
const open = (role: Role, more: Partial<Me> = {}) => {
  const sent = serve({ ...school, "GET /me": me(role, more) });
  render(<App />);
  return sent;
};
const title = () => screen.findByRole("heading", { level: 1, name: /which students may need help/ });

describe("what a first visitor sees", () => {
  it("opens a demonstration with what it is, asks for no student, and leads on", async () => {
    const sent = open("admin", { demo: true, key_needed: false, capacity: 8 });
    await title();
    expect(window.location.hash).toBe("#/welcome");
    expect(sent.map((s) => s.path)).toEqual(["/me"]);
    expect(await barriers()).toEqual([]);
    expect(screen.getByText(/nothing you do is saved/)).toBeTruthy();
    expect(screen.getByText("8 fit in today")).toBeTruthy();
    for (const [name, address] of [
      ["Advisor", "#/caseload"],
      ["Equity", "#/equity/harm"],
      ["Research", "#/research/students"],
    ])
      expect(screen.getByRole("link", { name }).getAttribute("href")).toBe(address);
    fireEvent.click(screen.getByRole("link", { name: "See today's students" }));
    expect(await screen.findByText(/fit in today\./)).toBeTruthy();
    fireEvent.click(screen.getByRole("link", { name: "What is this?" }));
    await title();
  });

  it("lets you try the decision, which is sent nowhere", async () => {
    const sent = open("admin", { demo: true });
    await title();
    const [yes, no] = ["Yes", "No"].map((name) => screen.getByRole("button", { name }));
    expect([yes, no].map((b) => b?.getAttribute("aria-pressed"))).toEqual(["false", "false"]);
    fireEvent.click(no as HTMLElement);
    expect(screen.getByText(/would now give a short reason/)).toBeTruthy();
    fireEvent.click(yes as HTMLElement);
    expect(screen.getByText(/would now offer S12345 tutoring/)).toBeTruthy();
    expect(sent.map((s) => s.path)).toEqual(["/me"]);
  });

  it("does not stand in the way at a school, where it is one click away", async () => {
    open("equity", { simulated: false });
    fireEvent.click(await screen.findByRole("link", { name: "What is this?" }));
    await title();
    expect(screen.getByRole("link", { name: "Open the equity review" })).toBeTruthy();
    expect(screen.queryByText("Three ways to look at it")).toBeNull();
    expect(screen.queryByText(/is simulated/)).toBeNull();
  });

  it("is for staff: a student gets their own page", async () => {
    window.location.hash = "#/welcome";
    open("student", { student_id: "S1" });
    await waitFor(() => expect(screen.getByText("How your course is going")).toBeTruthy());
    expect(screen.queryByText("What is this?")).toBeNull();
  });
});
