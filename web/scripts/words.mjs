// The student page's own words as JSON, for the sheet that native speakers check
// (scripts/language_sheet.py). Needs Node 22.18 or newer, which reads TypeScript.
import { WORDS } from "../src/student/words.ts";

const DAY = { en: "24 December", es: "24 de diciembre", fr: "24 décembre" };
const VALUE = { study_time_min: 120, avg_quiz_score: 64, quiz_attempts: 4, days_since_last_activity: 3 };

const out = {};
for (const [language, words] of Object.entries(WORDS)) {
  out[language] = {};
  for (const [key, text] of Object.entries(words)) {
    if (key === "record")
      for (const [f, say] of Object.entries(text)) out[language][`record.${f}`] = say(VALUE[f] ?? 0.55);
    else out[language][key] = typeof text === "function" ? text(DAY[language]) : text;
  }
}
console.log(JSON.stringify(out));
