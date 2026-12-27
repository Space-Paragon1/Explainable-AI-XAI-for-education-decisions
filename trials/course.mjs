// Opens XAI-ED from a course in a real Moodle or Canvas, with a real browser, as five different people.
//
//     node course.mjs people FOLDER SPLITS   writes people.json: who is in the course
//     node course.mjs register FOLDER        writes lti.json from what the platform has chosen (platform.json)
//     node course.mjs visit FOLDER           goes there as everybody; writes report.md and pictures
//
// .github/workflows/trials.yml puts it together; moodle_setup.php and canvas_setup.mjs make the course.
// The platform and XAI-ED have to be on two different hosts, as they are at a university: a browser
// treats cookies between two sites with more suspicion. Needs playwright-core and an installed Chrome.
// For a platform made for this and thrown away.
import { randomBytes } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const TOOL = process.env.TOOL ?? "http://127.0.0.1:8000";
const [what, folder, splits] = process.argv.slice(2);
const read = (name) => JSON.parse(readFileSync(join(folder, name), "utf8"));
const write = (name, value) => writeFileSync(join(folder, name), `${JSON.stringify(value, null, 2)}\n`);

/** Where the two platforms differ. */
const platforms = {
  moodle: {
    title: "Moodle",
    login_url: "/mod/lti/auth.php",
    keys_url: "/mod/lti/certs.php",
    signIn: {
      at: "/login/index.php",
      name: "#username",
      password: "#password",
      button: "#loginbtn",
      refused: "#loginerrormessage",
    },
    course: "/course/view.php?id=",
    link: "#region-main", // in the page itself: the list of contents beside it leads elsewhere
    names: [],
  },
  canvas: {
    title: "Canvas",
    login_url: "/api/lti/authorize_redirect",
    keys_url: "/api/lti/security/jwks",
    signIn: {
      at: "/login/canvas",
      name: "#pseudonym_session_unique_id",
      password: "#pseudonym_session_password",
      button: "#login_form [type=submit]",
      refused: ".ic-flash-error",
    },
    course: "/courses/",
    link: "#section-tabs",
    names: ["name", "given_name", "family_name"], // Canvas sends these with the number, or neither
  },
};

function people() {
  const [mine, other] = JSON.parse(readFileSync(splits, "utf8")).test_ids;
  const everybody = [
    { name: "student", who: "A student of this class", number: mine, other, teaches: false, ends: "student" },
    { name: "advisor", who: "An advisor on the list", number: "T1", teaches: true, ends: "advisor" },
    { name: "teacher", who: "A teacher who is not on the list", number: "T2", teaches: true, ends: "unknown_person" },
    { name: "stranger", who: "A student of another class", number: "S-elsewhere", teaches: false, ends: "unknown_person" },
    { name: "nobody", who: "A student without a number", number: "", teaches: false, ends: "unknown_person" },
  ];
  // A surname that is found again if XAI-ED writes it down somewhere, which it must not
  const surname = "Quillfeather";
  write("people.json", everybody.map((p) => ({ ...p, surname, password: randomBytes(12).toString("hex") })));
}

function register() {
  const { platform, site, issuer, client_id, deployment } = read("platform.json");
  const registered = {
    name: platform,
    issuer,
    client_id,
    deployments: [deployment],
    login_url: site + platforms[platform].login_url,
    keys_url: site + platforms[platform].keys_url,
    staff: { T1: "advisor" },
  };
  write("lti.json", { url: TOOL, platforms: [registered] });
}

/** What the platform said about somebody, read from the form it sent. It is signed, not secret. */
const said = (form) =>
  JSON.parse(Buffer.from(new URLSearchParams(form).get("id_token").split(".")[1], "base64url"));

/**
 * Moodle rebuilds its password field a moment after the page has opened, and what was typed is lost.
 * The first visit to a new Moodle is slow enough for that to happen, so this tries again.
 */
async function signIn(page, person, site, { title, signIn: form }) {
  for (let left = 3; left > 0; left--) {
    await page.goto(site + form.at);
    await page.fill(form.name, person.name);
    await page.fill(form.password, person.password);
    await page.click(form.button);
    const inside = await page.waitForFunction(
      (refused) => (location.pathname.startsWith("/login") ? document.querySelector(refused) && "no" : "yes"),
      form.refused,
    );
    if ((await inside.jsonValue()) === "yes") return;
    console.log(`${title} did not take the password of the ${person.name}.`);
  }
  throw new Error(`${title} refused the name and password three times.`);
}

/** Goes there in a browser of their own. If that stops, says where, and what was still on its way. */
async function visit(browser, person, chosen) {
  const context = await browser.newContext({ viewport: { width: 1200, height: 800 } });
  const waiting = new Set();
  context.on("request", (r) => waiting.add(r));
  for (const over of ["requestfinished", "requestfailed"]) context.on(over, (r) => waiting.delete(r));
  try {
    return await open(context, person, chosen);
  } catch (e) {
    const bare = (url) => url.split(/[?#]/)[0]; // what follows can hold a ticket
    console.log(`The ${person.name} stopped. Open: ${context.pages().map((p) => bare(p.url())).join(" ")}`);
    console.log(`Still on its way: ${[...waiting].map((r) => bare(r.url())).join(" ") || "nothing"}`);
    const last = context.pages().at(-1);
    await last?.screenshot({ path: join(folder, `${person.name}-stopped.png`), timeout: 5000 }).catch(() => {});
    throw e;
  } finally {
    await context.close();
  }
}

/** Signs in to the platform, clicks on the link in the course and looks at what opens. */
async function open(context, person, { platform, site, course }) {
  let form = null;
  context.on("request", (r) => {
    if (r.method() === "POST" && r.url() === `${TOOL}/lti/launch`) form = r.postData();
  });
  const page = await context.newPage();
  await signIn(page, person, site, platforms[platform]);
  // Not until everything on the page has loaded: Canvas's course page does not get there in 30 seconds
  await page.goto(site + platforms[platform].course + course, { waitUntil: "commit" });
  // It opens in a new window
  await page.locator(platforms[platform].link).getByRole("link", { name: "XAI-ED" }).first().click();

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
  return seen;
}

async function visits() {
  const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core").then((m) => m.default ?? m);
  const chosen = read("platform.json");
  const { title, names } = platforms[chosen.platform];
  const everybody = read("people.json");
  const browser = await chromium.launch({ channel: "chrome" });
  const rows = [];
  const wrong = [];
  let claims = {};
  const check = (right, text) => right || wrong.push(text);
  for (const person of everybody) {
    let seen;
    try {
      seen = await visit(browser, person, chosen);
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
  const more = given.filter((c) => !names.includes(c));
  check(more.length === 0, `${title} passed on ${more.join(", ")}, though it was told not to.`);
  const report = [
    `# ${title} ${chosen.version}`,
    "",
    "| Who opens XAI-ED from the course page | Should end as | Ended as |",
    "|---|---|---|",
    ...rows,
    "",
    ...(wrong.length ? ["**Not as it should be:**", "", ...wrong.map((w) => `- ${w}`)] : ["Everything as it should be."]),
    "",
    `What ${title} says about a person: ${Object.keys(claims).map((c) => `\`${c.split("/claim/").pop()}\``).join(", ")}.`,
    "",
  ].join("\n");
  writeFileSync(join(folder, "report.md"), report);
  console.log(report);
  process.exitCode = wrong.length ? 1 : 0;
}

await { people, register, visit: visits }[what]();
