import { describe, expect, it } from "vitest";
import type { Feature } from "./types";
import { chance, comparison, inWords, list, mention, outlook, places, plural, value } from "./words";
import { WORDS, ends } from "./student/words";

describe("what staff read", () => {
  it("names a value with its unit", () => {
    expect(value("study_time_min", 0)).toBe("0 min");
    expect(value("prereq_mastery", 0.111)).toBe("11%");
    expect(value("days_since_last_activity", 1.2)).toBe("1 day");
    expect(value("days_since_last_activity", 11.1)).toBe("11 days");
    expect(inWords("study_time_min", 25.3)).toBe("25 min a week");
  });
  it("never turns a missing record into a zero", () => {
    expect(value("study_time_min", null)).toBe("Not recorded");
    expect(mention("avg_quiz_score", null)).toBe("average quiz result not recorded");
    expect(comparison("study_time_min", null)).toBe("");
  });
  it("says which side of the middle is the better one", () => {
    expect(comparison("attendance_rate", 0.75)).toBe("Half of earlier students had more than 75%.");
    expect(comparison("days_since_last_activity", 4.9)).toContain("less than 5 days");
  });
  it("keeps the same words for the same chance everywhere", () => {
    for (const [risk, heading, cell] of [
      [0.95, "very likely", "Very likely"],
      [0.75, "likely", "Likely"],
      [0.55, "more likely than not", "More likely than not"],
      [0.2, "may miss", "Possible"],
    ] as const) {
      expect(outlook(risk)).toContain(heading);
      expect(chance(risk)).toBe(cell);
    }
  });
  it("counts properly", () => {
    expect(places(1)).toBe("1 place");
    expect(places(89.97)).toBe("90 places");
    expect(places(null)).toBe("no plan");
    expect(plural(0, "student")).toBe("0 students");
    expect(list(["a", "b", "c"])).toBe("a, b and c");
    expect(list([])).toBe("");
  });
});

describe("what a student reads", () => {
  it("says the same things in every language", () => {
    const { en, es, fr } = WORDS;
    for (const other of [es, fr]) {
      expect(Object.keys(other).sort()).toEqual(Object.keys(en).sort());
      expect(Object.keys(other.record).sort()).toEqual(Object.keys(en.record).sort());
    }
  });
  it("leaves out what would sound like the student's fault", () => {
    for (const words of Object.values(WORDS)) {
      expect(words.record).not.toHaveProperty("stress_index");
      expect(words.record).not.toHaveProperty("device_reliability");
    }
  });
  it("never speaks of risk, scores or other students", () => {
    const said = Object.values(WORDS).flatMap((w) => [
      ...Object.values(w).filter((v): v is string => typeof v === "string"),
      ...Object.values(w.record).map((say) => say(1)),
    ]);
    for (const text of said)
      expect(text).not.toMatch(/\brisk|riesgo|risque|probab|\bscore|puntuaci|\brank|clasificaci/i);
  });
  it("writes a step the way each language does", () => {
    const step = (l: "en" | "es" | "fr", f: Feature = "prereq_mastery") => ends(f, 0.111, 0.55, l);
    expect(step("en")).toEqual(["11%", "55%"]);
    expect(step("fr")).toEqual(["11\u00a0%", "55\u00a0%"]);
  });
});
