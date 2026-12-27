<?php
// Fills an empty Moodle for trials/course.mjs: a course, its people, and XAI-ED as a tool in it.
//
//     php moodle_setup.php http://127.0.0.1:8000 < people.json
//
// The tool gets the settings that docs/operations.md tells an administrator to enter, with
// names and e-mail addresses withheld. The last line printed says what Moodle has chosen: the
// numbers that go into the file for XAI_ED_LTI_FILE. For a Moodle made for this and thrown away.

define('CLI_SCRIPT', true);
require('/var/www/html/config.php');
require_once($CFG->libdir . '/testing/generator/lib.php');
require_once($CFG->dirroot . '/mod/lti/locallib.php');

$url = $argv[1];
$people = json_decode(stream_get_contents(STDIN), true, 512, JSON_THROW_ON_ERROR);
\core\cron::setup_user(); // everything below is done by the administrator
$make = new testing_data_generator();

$tool = lti_add_type(
    (object) ['state' => LTI_TOOL_STATE_CONFIGURED],
    (object) [
        'lti_typename' => 'XAI-ED',
        'lti_description' => '',
        'lti_toolurl' => "$url/lti/launch",
        'lti_ltiversion' => LTI_VERSION_1P3,
        'lti_keytype' => LTI_JWK_KEYSET,
        'lti_publickeyset' => "$url/lti/keys",
        'lti_initiatelogin' => "$url/lti/login",
        'lti_redirectionuris' => "$url/lti/launch",
        'lti_customparameters' => '',
        'lti_coursevisible' => LTI_COURSEVISIBLE_ACTIVITYCHOOSER,
        'lti_launchcontainer' => LTI_LAUNCH_CONTAINER_WINDOW,
        'lti_sendname' => LTI_SETTING_NEVER,
        'lti_sendemailaddr' => LTI_SETTING_NEVER,
        'lti_acceptgrades' => LTI_SETTING_NEVER,
    ]
);

$course = $make->create_course(['fullname' => 'A course', 'shortname' => 'course']);
$make->create_module('lti', [
    'course' => $course->id,
    'name' => 'XAI-ED',
    'typeid' => $tool,
    'launchcontainer' => LTI_LAUNCH_CONTAINER_DEFAULT,
    // Moodle's generator would fill these in, and a key of the link's own hides the tool's
    'resourcekey' => '',
    'password' => '',
    'instructorchoicesendname' => LTI_SETTING_NEVER,
    'instructorchoicesendemailaddr' => LTI_SETTING_NEVER,
    'instructorchoiceacceptgrades' => LTI_SETTING_NEVER,
]);

foreach ($people as $person) {
    $user = $make->create_user([
        'username' => $person['name'],
        'password' => $person['password'],
        'idnumber' => $person['number'],
        'firstname' => 'Trial',
        'lastname' => $person['surname'],
    ]);
    $make->enrol_user($user->id, $course->id, $person['teaches'] ? 'editingteacher' : 'student');
}

// The tours for newcomers would lie over the page
$DB->set_field('tool_usertours_tours', 'enabled', 0);
purge_all_caches();

echo "\n", json_encode([
    'platform' => 'moodle',
    'version' => $CFG->release,
    'site' => $CFG->wwwroot,
    'issuer' => $CFG->wwwroot,
    'client_id' => lti_get_type($tool)->clientid,
    'deployment' => (string) $tool,
    'course' => (int) $course->id,
], JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR), "\n";
