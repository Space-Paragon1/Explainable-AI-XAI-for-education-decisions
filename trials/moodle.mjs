// Opens XAI-ED from a course in a real Moodle, with a real browser, as five different people.
//
//     node moodle.mjs people FOLDER SPLITS   writes people.json: who is in the course
//     node moodle.mjs register FOLDER        writes lti.json from what Moodle has chosen (moodle.json)
//     node moodle.mjs visit FOLDER           goes there as everybody; writes report.md and pictures
//
// .github/workflows/trials.yml puts it together. Moodle and XAI-ED have to be on two different hosts,
// as they are at a university: a browser treats cookies between two sites with more suspicion.
// Needs playwright-core and an installed Chrome. For a Moodle made for this and thrown away.
import { randomBytes } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const TOOL = process.env.TOOL ?? "http://127.0.0.1:8000";
const [what, folder, splits] = process.argv.slice(2);
const read = (name) => JSON.parse(readFileSync(join(folder, name), "utf8"));
const write = (name, value) => writeFileSync(join(folder, name), `${JSON.stringify(value, null, 2)}\n`);

function people() {
  const [mine, other] = JSON.parse(readFileSync(splits, "utf8")).test_ids;
  const everybody = [
    { name: "student", who: "A student of this class", number: mine, other, teaches: false, ends: "student" },
    { name: "advisor", who: "An advisor on the list", number: "T1", teaches: true, ends: "advisor" },
    { name: "teacher", who: "A teacher who is not on the list", number: "T2", teaches: true, ends: "unknown_person" },
    { name: "stranger", who: "A student of another class", number: "S-elsewhere", teaches: false, ends: "unknown_person" },
    { name: "nobody", who: "A student without a number", number: "", teaches: false, ends: "unknown_person" },
  ];
  write("people.json", everybody.map((p) => ({ ...p, password: randomBytes(12).toString("hex") })));
}

function register() {
  const { issuer, client_id, deployment } = read("moodle.json");
  const moodle = {
    name: "moodle",
    issuer,
    client_id,
    deployments: [deployment],
    login_url: `${issuer}/mod/lti/auth.php`,
    keys_url: `${issuer}/mod/lti/certs.php`,
    staff: { T1: "advisor" },
  };
  write("lti.json", { url: TOOL, platforms: [moodle] });
}

/** What the platform said about somebody, read from the form it sent. It is signed, not secret. */
const said = (form) =>
  JSON.parse(Buffer.from(new URLSearchParams(form).get("id_token").split(".")[1], "base64url"));

/**
 * Moodle rebuilds its password field a moment after the page has opened, and what was typed is lost.
 * The first visit to a new Moodle is slow enough for that to happen, so this tries again.
 */
async function signIn(page, person, moodle) {
  for (let left = 3; left > 0; left--) {
    await page.goto(`${moodle.issuer}/login/index.php`);
    await page.fill("#username", person.name);
    await page.fill("#password", person.password);
    await page.click("#loginbtn");
    const inside = await page.waitForFunction(
      () => (location.pathname.startsWith("/login") ? document.querySelector("#loginerrormessage") && "no" : "yes"),
    );
    if ((await inside.jsonValue()) === "yes") return;
    console.log(`Moodle did not take the password of the ${person.name}.`);
  }
  throw new Error("Moodle refused the name and password three times.");
}

/** Signs in to Moodle, clicks on the link in the course and looks at what opens. */
async function visit(browser, person, moodle) {
  const context = await browser.newContext({ viewport: { width: 1200, height: 800 } });
  let form = null;
  context.on("request", (r) => {
    if (r.method() === "POST" && r.url() === `${TOOL}/lti/launch`) form = r.postData();
  });
  const page = await context.newPage();
  await signIn(page, person, moodle);
  await page.goto(`${moodle.issuer}/course/view.php?id=${moodle.course}`);
  // In the page itself: the list of contents beside it leads elsewhere. Moodle opens a new window.
  await page.locator("#region-main").getByRole("link", { name: "XAI-ED" }).first().click();

  let app;
  for (const until = Date.now() + 30_000; !app; await page.waitForTimeout(100)) {
    app = context.pages().find((p) => p.url().startsWith(`${TOOL}/app/`));
    if (!app && Date.now() > until) {
      const at = context.pages().map((p) => p.url());
      throw new Error(`XAI-ED did not open. The browser is at ${at.join(" and ")}`);
    }
  }
  await app.waitForURL((url) => !url.hash.startsWith("#/from-course") || url.hash.includes("/problem/"));
  await app.getByRole("heading").first().waitFor();
  await app.screenshot({ path: join(folder, `${person.name}.png`) });

  const problem = new URL(app.url()).hash.split("/problem/")[1];
  const seen = { ends: problem, claims: said(form) };
  if (!problem) {
    const status = (path) =>
      app.evaluate(async (path) => {
        const headers = { Authorization: `Bearer ${sessionStorage.getItem("xai-ed-key")}` };
        const answer = await fetch(`/v1${path}`, { headers });
        return [answer.status, answer.ok ? await answer.json() : null];
      }, path);
    const [, me] = await status("/me");
    seen.ends = me.role;
    seen.number = me.student_id;
    seen.queue = (await status("/queue?model=ebm"))[0];
    if (person.other) seen.other = (await status(`/students/${person.other}/page`))[0];
    // The same statement once more, as somebody would who had copied it
    const again = await context.request.post(`${TOOL}/lti/launch`, {
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      data: form,
      maxRedirects: 0,
    });
    seen.again = again.headers().location.split("/problem/")[1] ?? "let in";
  }
  await context.close();
  return seen;
}

async function visits() {
  const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core").then((m) => m.default ?? m);
  const moodle = read("moodle.json");
  const everybody = read("people.json");
  const browser = await chromium.launch({ channel: "chrome" });
  const rows = [];
  const wrong = [];
  let claims = {};
  const check = (right, text) => right || wrong.push(text);
  for (const person of everybody) {
    let seen;
    try {
      seen = await visit(browser, person, moodle);
    } catch (e) {
      seen = { ends: `stopped: ${e.message.split("\n")[0]}`, claims: {} };
    }
    rows.push(`| ${person.who} | ${person.ends} | ${seen.ends} |`);
    check(seen.ends === person.ends, `${person.who}: ${seen.ends} instead of ${person.ends}.`);
    if (person.ends === "student" && seen.ends === "student") {
      check(seen.number === person.number, `The student got the page of ${seen.number}.`);
      check(seen.other === 403, `The student asked for another student's page and got ${seen.other}.`);
      check(seen.queue === 403, `The student asked for the caseload and got ${seen.queue}.`);
    }
    if (person.ends === "advisor") check(seen.queue === 200, `The advisor's caseload: ${seen.queue}.`);
    if (seen.again) check(seen.again === "expired", `A used statement was ${seen.again}.`);
    claims = { ...claims, ...seen.claims };
  }
  await browser.close();
  const extras = claims["https://purl.imsglobal.org/spec/lti/claim/ext"]; // a login name would be here
  const given = Object.keys({ ...claims, ...extras }).filter((c) => /name|email|picture/.test(c));
  check(given.length === 0, `Moodle passed on ${given.join(", ")}, though it was told not to.`);
  const report = [
    `# Moodle ${moodle.version}`,
    "",
    "| Who opens XAI-ED from the course page | Should end as | Ended as |",
    "|---|---|---|",
    ...rows,
    "",
    ...(wrong.length ? ["**Not as it should be:**", "", ...wrong.map((w) => `- ${w}`)] : ["Everything as it should be."]),
    "",
    `What Moodle says about a person: ${Object.keys(claims).map((c) => `\`${c.split("/claim/").pop()}\``).join(", ")}.`,
    "",
  ].join("\n");
  writeFileSync(join(folder, "report.md"), report);
  console.log(report);
  process.exitCode = wrong.length ? 1 : 0;
}

await { people, register, visit: visits }[what]();
