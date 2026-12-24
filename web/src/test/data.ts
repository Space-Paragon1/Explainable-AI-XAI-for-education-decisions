import type { Contest, Decision, Me, MyPage, QueueRow, Role, Student } from "../types";

export const me = (role: Role, more: Partial<Me> = {}): Me => ({
  name: "ana",
  role,
  student_id: null,
  key_needed: true,
  simulated: true,
  live_model: "ebm",
  models: [
    { name: "logreg", label: "Logistic Regression", glass_box: true },
    { name: "ebm", label: "Explainable Boosting", glass_box: true },
  ],
  capacity: 10,
  prediction_week: 6,
  ...more,
});

export const row = (student_id: string, more: Partial<QueueRow> = {}): QueueRow => ({
  student_id,
  at_risk: 0.93,
  model_cannot_tell: false,
  next_step: "Support, then a plan",
  effort: 90,
  support: ["tutoring"],
  contested: false,
  today: true,
  decision: null,
  ...more,
});

export const student = (student_id: string, more: Partial<Student> = {}): Student => ({
  student_id,
  model: "ebm",
  prediction: {
    flagged_at_risk: true,
    mastery_probability: 0.07,
    at_risk_probability: 0.93,
    decision_threshold: 0.82,
    conformal: { level: 0.9, refer_to_human: false, refer_band: [0.63, 0.91] },
    missing_features: [],
  },
  record: [
    { feature: "prereq_mastery", value: 0.111, typical: 0.53, with_support: 0.261 },
    { feature: "study_time_min", value: 0, typical: 221.3, with_support: 25.3 },
    { feature: "attendance_rate", value: 0.546, typical: 0.75, with_support: 0.56 },
    { feature: "avg_quiz_score", value: 81, typical: 70.5, with_support: 81 },
  ],
  reasons: [
    { feature: "prereq_mastery", effect: -2.18, firm: true, margin: 0.59 },
    { feature: "study_time_min", effect: -1.3, firm: true, margin: 0.47 },
    { feature: "avg_quiz_score", effect: 0.9, firm: true, margin: 0.38 },
  ],
  advice: {
    options: [
      { changes: { study_time_min: { from: 0, to: 226.3 } }, effort: 149.9, plausible: true },
    ],
    holds: true,
    support: ["tutoring"],
    after_support: {
      enough: false,
      option: {
        changes: { study_time_min: { from: 25.3, to: 144 } },
        effort: 90,
        plausible: true,
      },
    },
  },
  weeks: [],
  decisions: [],
  contests: [],
  ...more,
});

export const decision = (support: boolean, more: Partial<Decision> = {}): Decision => ({
  id: "d1",
  at: "2026-12-24T13:51:24+00:00",
  by: "ana",
  model: "ebm",
  support,
  flagged: true,
  reason: null,
  note: "",
  ...more,
});

export const contest = (student_id: string, more: Partial<Contest> = {}): Contest => ({
  id: "c1",
  at: "2026-12-22T09:00:00+00:00",
  student_id,
  about: [],
  note: "I study offline.",
  answer: null,
  ...more,
});

export const page = (more: Partial<MyPage> = {}): MyPage => ({
  student_id: "S1",
  language: "en",
  parts: [
    { kind: "open", text: "You are working towards mastery, and some support now can help." },
    {
      kind: "step",
      text: "Try to raise your study time from 0 to 226 minutes a week.",
      feature: "study_time_min",
      from: 0,
      to: 226.3,
    },
    { kind: "support", text: "Your school can help too: ask about tutoring." },
    { kind: "close", text: "This is an estimate, not a judgement about you." },
  ],
  record: [
    { feature: "study_time_min", value: 0 },
    { feature: "attendance_rate", value: null },
  ],
  contests: [],
  ...more,
});
