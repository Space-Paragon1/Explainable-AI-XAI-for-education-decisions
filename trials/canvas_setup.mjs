// Makes an empty Canvas ready for trials/course.mjs.
//
//     node canvas_setup.mjs settings FOLDER SITE   writes what Canvas's own example settings leave open
//     node canvas_setup.mjs course SITE TOOL < people.json > platform.json
//
// The second one makes a course, its people, and XAI-ED as a tool in it. It uses the interface that
// Canvas documents for administrators, with the key in CANVAS_TOKEN, and gives the tool the settings
// that docs/operations.md tells an administrator to enter. What it prints says what Canvas has
// chosen: the numbers that go into the file for XAI_ED_LTI_FILE. For a Canvas made for this and
// thrown away.
import { generateKeyPairSync, randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

/** Canvas's examples come with signing keys of 512 bits, which anybody could break. */
function signingKey() {
  const { privateKey } = generateKeyPairSync("rsa", { modulusLength: 2048 });
  const kid = `${new Date().toISOString()}_${randomUUID()}`;
  return JSON.stringify({ ...privateKey.export({ format: "jwk" }), kid, alg: "RS256", use: "sig" });
}

function settings(folder, site) {
  // JSON is YAML, too
  const write = (name, production) =>
    writeFileSync(join(folder, `${name}.yml`), `${JSON.stringify({ production }, null, 2)}\n`);
  write("domain", { domain: new URL(site).host, ssl: false });
  const keys = ["past", "present", "future"].map((when) => [`jwk-${when}.json`, signingKey()]);
  write("dynamic_settings", { store: { canvas: { "lti-keys": Object.fromEntries(keys) } } });
  // Otherwise Canvas keeps nobody signed in over a connection that is not encrypted
  mkdirSync(join(folder, "environments"), { recursive: true });
  writeFileSync(join(folder, "environments", "production-local.rb"), "config.force_ssl = false\n");
}

async function course(site, tool) {
  const people = JSON.parse(readFileSync(0, "utf8"));
  const ask = async (path, body) => {
    const answer = await fetch(`${site}/api/v1/${path}`, {
      method: body ? "POST" : "GET",
      headers: { Authorization: `Bearer ${process.env.CANVAS_TOKEN}`, "Content-Type": "application/json" },
      body: body && JSON.stringify(body),
    });
    const text = await answer.text();
    if (!answer.ok) throw new Error(`Canvas answered ${answer.status} to ${path}: ${text.slice(0, 500)}`);
    return JSON.parse(text);
  };

  const university = `accounts/${(await ask("accounts/self")).id}`;
  const app = await ask(`${university}/lti_registrations`, {
    name: "XAI-ED",
    workflow_state: "on",
    configuration: {
      title: "XAI-ED",
      oidc_initiation_url: `${tool}/lti/login`,
      redirect_uris: [`${tool}/lti/launch`],
      target_link_uri: `${tool}/lti/launch`,
      public_jwk_url: `${tool}/lti/keys`,
      privacy_level: "name_only", // the least that lets the student's number through
      scopes: [],
      launch_settings: {},
      placements: [
        {
          placement: "course_navigation",
          message_type: "LtiResourceLinkRequest",
          text: "XAI-ED",
          windowTarget: "_blank",
        },
      ],
    },
  });

  const { id } = await ask(`${university}/courses`, { course: { name: "A course", course_code: "course" }, offer: true });
  const link = await ask(`courses/${id}/external_tools`, { client_id: app.developer_key_id });
  for (const person of people) {
    const user = await ask(`${university}/users`, {
      user: { name: `${person.name} ${person.surname}`, skip_registration: true, terms_of_use: true },
      pseudonym: {
        unique_id: person.name,
        password: person.password,
        send_confirmation: false,
        ...(person.number && { sis_user_id: person.number }),
      },
    });
    const type = person.teaches ? "TeacherEnrollment" : "StudentEnrollment";
    await ask(`courses/${id}/enrollments`, { enrollment: { user_id: user.id, type, enrollment_state: "active" } });
  }

  const chosen = {
    platform: "canvas",
    version: process.env.VERSION,
    site,
    issuer: "https://canvas.instructure.com", // of every Canvas, wherever it is
    client_id: String(app.developer_key_id),
    deployment: link.deployment_id,
    course: id,
  };
  console.log(JSON.stringify(chosen, null, 2));
}

const [what, ...given] = process.argv.slice(2);
await { settings, course }[what](...given);
