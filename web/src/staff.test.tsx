import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { LineChart } from "./charts";
import { headline } from "./equity/groups";
import { toCsv } from "./research/Research";
import { me } from "./test/data";
import { Refusal, barriers, serve } from "./test/server";
import type { Check, Equity, Flagged, Gap } from "./types";

const gap = (worst: string, size: number, p_value: number): Gap => ({
  gap: size,
  worst,
  interval: [size / 2, 2 * size],
  by_chance: 0.1,
  p_value,
});
const own = (missed: Gap | null, needless: Gap | null): Equity["models"][string] => ({
  axes: {
    ses_index: {
      groups: {
        "High SES": { n: 186, missed_support: 0.41, stigma: 0.21 },
        "Low SES": { n: 12, missed_support: null, stigma: 0.32 },
      },
      gaps: { missed_support: missed, stigma: needless },
    },
    first_gen: {
      groups: { "First-gen": { n: 215, missed_support: 0.23, stigma: 0.4 } },
      gaps: {},
    },
  },
});
const mean = (m: number) => ({ mean: m, interval: [m / 2, 2 * m] as [number, number] });
const equity: Equity = {
  evaluation: { n_audit: 600 },
  models: { ebm: own(gap("High SES", 0.26, 0.007), gap("Low SES", 0.11, 0.058)) },
  mitigation: {
    courses: {
      logreg: [
        { method: "none", strength: 0, gap_ses_index: mean(0.156), mean_harm: mean(0.272), on_front: true },
        { method: "reweighing", strength: 4, gap_ses_index: mean(0.078), mean_harm: mean(0.283), on_front: true },
      ],
    },
  },
};
const check = (more: Partial<Check>): Check => ({
  at: "2026-12-24T13:52:43+00:00",
  label: "Spring 2026",
  n: 140,
  verdict: "ok",
  findings: [],
  outcomes: null,
  ...more,
});
const flagged = (student_id: string): Flagged => ({
  student_id,
  p_mastery: 0.2,
  below_by: 0.62,
  effort: null,
  next_step: "Talk first",
  model_cannot_tell: false,
  groups: ["Low SES"],
});

function open(at: string, more = {}, role: "equity" | "researcher" = "equity") {
  window.location.hash = at;
  const sent = serve({ "GET /me": me(role), "GET /equity": equity, ...more });
  render(<App />);
  return sent;
}

describe("the equity review", () => {
  it("names the groups a harm clearly falls on, and no others", () => {
    expect(headline(own(gap("High SES", 0.26, 0.007), gap("Low SES", 0.11, 0.4)))).toBe(
      "High SES students are missed most.",
    );
    expect(headline(own(gap("High SES", 0.02, 0.8), null))).toBe(
      "No group is clearly harmed more than another in this class.",
    );
  });

  it("does not put a number on a group that is too small", async () => {
    open("#/equity/harm");
    const small = (await screen.findByRole("rowheader", { name: "Low SES" })).closest("tr");
    expect(small?.textContent).toContain("Too few to tell");
    expect(small?.textContent).not.toContain("0%0");
    expect(await barriers()).toEqual([]);
  });

  it("says how to get a result that is not there", async () => {
    open("#/equity/harm", { "GET /equity": { ...equity, models: {} } });
    expect(await screen.findByText(/xai-ed equity/)).toBeTruthy();
  });

  it("compares with doing nothing, even when a fix beats that at everything", async () => {
    const all = Object.values(equity.mitigation.courses).flat();
    const beaten = { logreg: all.map((f) => ({ ...f, on_front: f.method !== "none" })) };
    open("#/equity/help", { "GET /equity": { ...equity, mitigation: { courses: beaten } } });
    expect(await screen.findByRole("rowheader", { name: "Do nothing" })).toBeTruthy();
    expect(screen.queryByText(/Nothing to show yet/)).toBeNull();
  });

  it("explains a check of a class, and judges none that is too small", async () => {
    open("#/equity/classes", {
      "GET /monitoring": [
        check({ label: "Autumn", verdict: "retrain", outcomes: { missed: 0.5, needless: 0.1 } }),
        check({ label: "Evening", n: 12, verdict: "retrain" }),
      ],
    });
    expect(
      await screen.findByRole("heading", { name: "The model does not hold up in 1 of 1 class." }),
    ).toBeTruthy();
    const evening = screen.getByRole("rowheader", { name: /Evening/ }).closest("tr");
    expect(evening?.textContent).toContain("Too few to tell");
    expect(evening?.textContent).toContain("Not known yet");
    expect(await barriers()).toEqual([]);
  });

  it("starts from nothing without falling over", async () => {
    open("#/equity/decisions", {
      "GET /decisions/groups": { decided: 0, said_no: 0, reasons: {}, groups: [], min_decisions: 10 },
    });
    expect(await screen.findByText("No decision has been recorded yet.")).toBeTruthy();
  });
});

describe("research", () => {
  const rows = Array.from({ length: 12 }, (_, i) => flagged(`S${i + 10}`));
  it("lists the students, page by page, and finds one", async () => {
    open("#/research/students", { "GET /flagged": rows }, "researcher");
    expect(await screen.findByText("Rows 1 to 10 of 12")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByText("Rows 11 to 12 of 12")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Find"), { target: { value: "s13" } });
    expect(screen.getByText("Rows 1 to 1 of 1")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Find"), { target: { value: "nobody" } });
    expect(screen.getByText("No student matches.")).toBeTruthy();
  });

  it("asks again for another model", async () => {
    const sent = open("#/research/students", { "GET /flagged": rows }, "researcher");
    fireEvent.change(await screen.findByLabelText("Model"), { target: { value: "logreg" } });
    await waitFor(() =>
      expect(sent.filter((s) => s.path === "/flagged").at(-1)?.query.get("model")).toBe("logreg"),
    );
  });

  it("shows what failed with a number to give to support", async () => {
    const copy = vi.fn(async () => {});
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: copy } });
    open("#/research/students", { "GET /flagged": new Refusal(500, "It broke.") }, "researcher");
    fireEvent.click(await screen.findByRole("button", { name: "Copy details for support" }));
    expect(copy).toHaveBeenCalledWith(expect.stringContaining("Status 500. Request req-1."));
    expect(await screen.findByRole("button", { name: "Copied" })).toBeTruthy();
  });

  it("exports what a spreadsheet can read", () => {
    expect(toCsv([{ a: 'said "no", twice', b: null, c: 0.1234567 }])).toBe(
      'a,b,c\n"said ""no"", twice",,0.1234567',
    );
    expect(toCsv([])).toBe("");
  });
});

it("a chart gives its numbers as a table, with gaps where nothing was recorded", () => {
  render(
    <LineChart
      title="Study time"
      lines={[
        { name: "S1", look: "own", points: [[1, 10], [2, null], [3, 30]] },
        { name: "Typical", look: "typical", points: [[1, 20], [2, 21], [3, 22]] },
      ]}
      xName="Week"
      yName="Minutes"
      xRange={[1, 3]}
      yRange={[0, 40]}
      xTicks={[1, 2, 3]}
      yTicks={[0, 40]}
      xText={String}
      yText={String}
    />,
  );
  const drawing = screen.getByRole("img", { name: "Study time" });
  expect(drawing.querySelector("path.own")?.getAttribute("d")?.match(/M/g)).toHaveLength(2);
  const table = within(screen.getByRole("table", { hidden: true }));
  expect(table.getByText("Not recorded")).toBeTruthy();
  expect(table.getAllByRole("row", { hidden: true })).toHaveLength(4);
});
