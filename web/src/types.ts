// What the API answers (see /docs). Only the fields the screens use.

export type Role = "student" | "advisor" | "equity" | "researcher" | "admin";
export type Feature =
  | "study_time_min"
  | "practice_completion_rate"
  | "avg_quiz_score"
  | "quiz_attempts"
  | "hint_usage_rate"
  | "attendance_rate"
  | "days_since_last_activity"
  | "stress_index"
  | "prereq_mastery"
  | "device_reliability";
export type Support = "device_loan" | "tutoring" | "flexible_schedule";
export type Language = "en" | "es" | "fr";

export interface Model {
  name: string;
  label: string;
  glass_box: boolean;
}
export interface Me {
  name: string;
  role: Role;
  student_id: string | null;
  key_needed: boolean;
  simulated: boolean;
  demo?: boolean; // open to everybody, and nothing is saved
  live_model: string;
  models?: Model[]; // staff only, with the next two
  capacity?: number;
  prediction_week?: number;
}

export interface Decision {
  id: string;
  at: string;
  by: string;
  model: string;
  support: boolean;
  flagged: boolean;
  reason: string | null;
  note: string;
}
export interface Contest {
  id: string;
  at: string;
  student_id: string;
  about: Feature[];
  note: string;
  answer: { at: string; by: string; outcome: string; note: string } | null;
}
export interface QueueRow {
  student_id: string;
  at_risk: number;
  model_cannot_tell: boolean;
  next_step: string;
  effort: number | null;
  support: Support[];
  contested: boolean;
  today: boolean;
  decision: Decision | null;
}

export type Changes = Partial<Record<Feature, { from: number; to: number }>>;
export interface Plan {
  changes: Changes;
  effort: number;
  plausible: boolean;
}
export interface Advice {
  options: Plan[];
  holds: boolean;
  support: Support[];
  after_support: { enough: boolean; option: Plan | null } | null;
}
export interface Reason {
  feature: Feature;
  effect: number;
  firm: boolean | null;
  margin: number | null;
}
export interface RecordRow {
  feature: Feature;
  value: number | null;
  typical: number | null;
  with_support: number | null;
}
type Weekly = Partial<Record<Feature, number | null>>;
export interface Student {
  student_id: string;
  model: string;
  prediction: {
    flagged_at_risk: boolean;
    mastery_probability: number;
    at_risk_probability: number;
    decision_threshold: number;
    conformal?: { level: number; refer_to_human: boolean; refer_band: [number, number] } | null;
    missing_features?: Feature[];
  };
  record: RecordRow[];
  reasons: Reason[];
  advice: Advice | null;
  weeks: { week: number; student: Weekly; typical: Weekly }[];
  decisions?: Decision[]; // advisors only, with the next one
  contests?: Contest[];
}
export interface WhatIf {
  enough: boolean;
  at_risk_probability: number;
  decision_threshold: number;
  refer_to_human: boolean;
  record: Record<Feature, number | null>;
}

export interface Part {
  kind: "open" | "strength" | "step" | "support" | "close";
  text: string;
  feature?: Feature;
  from?: number;
  to?: number;
}
export interface MyPage {
  student_id: string;
  language: Language;
  parts: Part[];
  record: { feature: Feature; value: number | null }[];
  contests: Contest[];
}

export interface ClassList {
  predictions: {
    student_id: string;
    flagged_at_risk: boolean;
    at_risk_probability: number;
    conformal?: { refer_to_human: boolean } | null;
    missing_features?: Feature[];
  }[];
  problems: { line: number; column: string; problem: string }[];
  n_rows: number;
  ignored_columns: string[];
}

// ── Groups ──────────────────────────────────────────────────────────────────

export type Harm = "missed_support" | "stigma"; // "stigma" is the API's name for a needless flag
export interface Mean {
  mean: number;
  interval: [number, number];
}
export interface GroupHarm {
  n: number;
  missed_support: number | null;
  stigma: number | null;
}
export interface Gap {
  gap: number;
  worst: string;
  interval: [number, number];
  by_chance: number;
  p_value: number;
}
export interface Fix {
  method: string;
  strength: number;
  gap_ses_index: Mean;
  mean_harm: Mean;
  on_front: boolean;
}
export interface Equity {
  evaluation: { n_audit: number };
  models: Record<
    string,
    {
      axes: Record<
        string,
        { groups: Record<string, GroupHarm>; gaps: Partial<Record<Harm, Gap | null>> }
      >;
    }
  >;
  mitigation: { courses: Record<string, Fix[]> };
}
export interface EffortRow {
  axis: string;
  group: string;
  flagged: number;
  with_plan: number;
  no_plan: number;
  effort: number | null;
  effort_left: number | null;
}
export interface Check {
  at: string;
  label: string;
  n: number;
  verdict: "ok" | "watch" | "retrain";
  findings: { about: string; level: string; text: string }[];
  outcomes: { missed?: number; needless?: number } | null;
}
export interface DecisionsByGroup {
  decided: number;
  said_no: number;
  reasons: Record<string, number>;
  groups: { axis: string; group: string; decided: number | null; said_no: number | null }[];
  min_decisions: number;
}

// ── Research ────────────────────────────────────────────────────────────────

export interface Flagged {
  student_id: string;
  p_mastery: number;
  below_by: number;
  effort: number | null;
  next_step: string;
  model_cannot_tell: boolean;
  groups: string[];
}
type Interval = [number, number];
export interface Metrics {
  metrics: Record<string, Record<string, number>>;
  confidence_intervals: Record<string, Record<string, Interval>>;
  evaluation: { ci_level?: number };
  conformal: Record<
    string,
    {
      rule?: { level: number; n_at_risk: number; n_on_track: number };
      metrics: Record<string, number>;
      confidence_intervals: Record<string, Interval>;
    }
  >;
}
export interface Curves {
  n: number;
  calibration: { said: number; happened: number }[];
  roc: { needless: number; caught: number }[];
  sweep: { threshold: number; missed_support: number; needless_flag: number }[];
  in_use: { threshold: number; missed_support: number; needless_flag: number };
}
interface Scores {
  metrics: Record<string, number>;
  confidence_intervals: Record<string, Interval>;
}
export interface Checks {
  datasets: Record<
    string,
    { models: Record<string, { faithfulness: Scores; stability: Scores } | undefined> }
  >;
}
export interface Quality {
  models: Record<string, { methods?: { n_students: number; scores: Record<string, Scores> } }>;
}
export interface AdviceQuality {
  models: Record<string, { methods: Record<string, Record<string, Mean>> } | undefined>;
}
export interface Manifest {
  created_at: string;
  data_sha256: string;
  model_sha256?: string;
  git?: { commit: string | null };
}

// ── The study ───────────────────────────────────────────────────────────────

export interface StudyAbout {
  title: string;
  who: string;
  contact: string;
  complaints: string;
  approval: string;
  minutes: number;
  pay: string;
  open: boolean;
  preview: boolean;
  cases: number;
  threshold: number;
  share_in_need: number;
}
export type Shows = "none" | "bars" | "ranges" | "plans" | "sentences";
export interface Software {
  at_risk: number;
  suggests_support: boolean;
  shows: Shows;
  reasons?: { feature: Feature; effect: number; margin?: number }[];
  plans?: Plan[];
  sentences?: string[];
}
interface Turn {
  preview: boolean;
  of: number;
}
export interface CaseTurn extends Turn {
  stage: "case";
  step: string;
  number: number;
  record: { feature: Feature; value: number; typical: number }[];
  first: { support: boolean; sure: number } | null; // with the next one: null until it is saved
  software: Software | null;
}
export interface CheckTurn extends Turn {
  stage: "check";
  step: string;
  choose: boolean;
}
export interface QuestionsTurn extends Turn {
  stage: "questions";
  step: string;
  questions: string[];
  scale: string[];
}
export interface StudyEnd extends Turn {
  stage: "done";
  stopped: boolean;
  saw: string;
  software_wrong: number;
  cases: {
    number: number;
    needed_support: boolean;
    software: boolean;
    first: boolean;
    final: boolean;
  }[];
  contact: string;
  completion_code: string;
}
export type StudyTurn = CaseTurn | CheckTurn | QuestionsTurn | StudyEnd;
