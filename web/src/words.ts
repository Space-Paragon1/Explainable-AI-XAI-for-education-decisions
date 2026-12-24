import type { Feature, Support } from "./types";

// Plain words for staff. Exact numbers stay one click away ("Exact numbers").

const SHARES = new Set<Feature>([
  "practice_completion_rate",
  "hint_usage_rate",
  "attendance_rate",
  "prereq_mastery",
  "device_reliability",
]);

export const NAMES: Record<Feature, string> = {
  study_time_min: "Study time",
  practice_completion_rate: "Practice completed",
  avg_quiz_score: "Average quiz result",
  quiz_attempts: "Practice quizzes taken",
  hint_usage_rate: "Use of hints",
  attendance_rate: "Attendance",
  days_since_last_activity: "Days since last active",
  stress_index: "Stress, from the survey",
  prereq_mastery: "Grasp of earlier topics",
  device_reliability: "Access to a reliable device",
};
/** Under a large number: "11%" and "grasp of earlier topics". */
export const CAPTIONS: Record<Feature, string> = {
  study_time_min: "study time a week",
  practice_completion_rate: "of the practice completed",
  avg_quiz_score: "average quiz result, out of 100",
  quiz_attempts: "practice quizzes taken",
  hint_usage_rate: "use of hints",
  attendance_rate: "attendance",
  days_since_last_activity: "since last active",
  stress_index: "stress, from 0 to 1 (survey)",
  prereq_mastery: "grasp of earlier topics",
  device_reliability: "access to a reliable device",
};
export const SUPPORT: Record<Support, string> = {
  device_loan: "Lend a reliable laptop",
  tutoring: "Tutoring on earlier topics",
  flexible_schedule: "Flexible deadlines",
};
export const REASONS: [string, string][] = [
  ["knows_more", "I know something the records do not show"],
  ["record_wrong", "A record is wrong or out of date"],
  ["already_supported", "The student already gets support"],
  ["talked_to_student", "I have talked to the student"],
  ["other", "Another reason"],
];
const GROUPS: Record<string, string> = { "First-gen": "First-generation" };
export const groupName = (g: string) => GROUPS[g] ?? g;

export const percent = (share: number, digits = 0) => `${(100 * share).toFixed(digits)}%`;
export const points = (share: number) => (100 * share).toFixed(1);

/** "0 min", "11%", "48", "11 days". */
export function value(f: Feature, v: number | null): string {
  if (v === null) return "Not recorded";
  if (SHARES.has(f)) return percent(v);
  if (f === "study_time_min") return `${v.toFixed(0)} min`;
  if (f === "days_since_last_activity") return `${v.toFixed(0)} ${v.toFixed(0) === "1" ? "day" : "days"}`;
  return f === "stress_index" ? v.toFixed(2) : v.toFixed(0);
}
/** The same, as part of a sentence or a table cell. */
export function inWords(f: Feature, v: number | null): string {
  if (v === null) return "not recorded";
  return f === "study_time_min" ? `${value(f, v)} a week` : value(f, v);
}
const ALSO: Partial<Record<Feature, (v: string) => string>> = {
  study_time_min: (v) => `study time ${v} a week`,
  avg_quiz_score: (v) => `average quiz result ${v}`,
  days_since_last_activity: (v) => `last active ${v} ago`,
  prereq_mastery: (v) => `earlier topics ${v}`,
  stress_index: (v) => `stress ${v} from 0 to 1`,
  device_reliability: (v) => `reliable device ${v}`,
};
/** "attendance 55%", "last active 11 days ago", "average quiz result not recorded". */
export function mention(f: Feature, v: number | null): string {
  if (v === null) return `${NAMES[f].toLowerCase()} not recorded`;
  return ALSO[f]?.(value(f, v)) ?? `${NAMES[f].toLowerCase()} ${value(f, v)}`;
}

const LESS_IS_BETTER: Feature[] = ["days_since_last_activity", "stress_index", "hint_usage_rate"];
/** The middle of earlier students, as something to compare a value with. */
export function comparison(f: Feature, typical: number | null): string {
  if (typical === null) return "";
  const side = LESS_IS_BETTER.includes(f) ? "less than" : "more than";
  return `Half of earlier students had ${side} ${inWords(f, typical)}.`;
}

/** How likely it is to miss mastery, for a heading: "is very likely to miss mastery". */
export function outlook(risk: number): string {
  if (risk >= 0.9) return "is very likely to miss mastery";
  if (risk >= 0.7) return "is likely to miss mastery";
  if (risk >= 0.5) return "is more likely than not to miss mastery";
  return "may miss mastery";
}
/** The same for a table cell: "Very likely". */
export function chance(risk: number): string {
  if (risk >= 0.9) return "Very likely";
  if (risk >= 0.7) return "Likely";
  return risk >= 0.5 ? "More likely than not" : "Possible";
}

export function day(at: string, language = "en"): string {
  return new Date(at).toLocaleDateString(language === "en" ? "en-GB" : language, {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}
export const places = (n: number | null) =>
  n === null ? "no plan" : `${Math.round(n)} ${Math.round(n) === 1 ? "place" : "places"}`;
export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
/** "a", "a and b", "a, b and c". */
export function list(items: string[]): string {
  return items.length < 2 ? (items[0] ?? "") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}
export const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
