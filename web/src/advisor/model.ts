import type { Advice, Plan, Reason, RecordRow, Student } from "../types";
import { useSession } from "../ui";

/** The model whose results advisors see: the one the school has put to use. */
export function useModel(): string {
  const { me } = useSession();
  const names = me.models?.map((m) => m.name) ?? [];
  return names.includes(me.live_model) ? me.live_model : (names[0] ?? me.live_model);
}

/** What counts most against the student, at most three; the rest is mentioned below them. */
export function mainReasons(student: Student): (Reason & { row: RecordRow })[] {
  const rows = new Map(student.record.map((r) => [r.feature, r]));
  return student.reasons
    .filter((r) => r.effect < 0)
    .slice(0, 3)
    .flatMap((r) => {
      const row = rows.get(r.feature);
      return row ? [{ ...r, row }] : [];
    });
}

export interface Suggested {
  plan: Plan | null; // what is left for the student to change
  withSupport: boolean; // does it count on the school's support?
  enough: boolean; // support alone would do
}
/** The plan the queue names: after support where there is any to give, else on their own. */
export function suggested(advice: Advice | null): Suggested {
  const after = advice?.after_support;
  if (after?.enough) return { plan: null, withSupport: true, enough: true };
  if (after?.option) return { plan: after.option, withSupport: true, enough: false };
  return { plan: advice?.options[0] ?? null, withSupport: false, enough: false };
}
