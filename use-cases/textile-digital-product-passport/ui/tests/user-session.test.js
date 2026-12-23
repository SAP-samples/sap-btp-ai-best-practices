/**
 * Tests for ui/src/modules/user-session.js: initials and Sign Out visibility.
 *
 * Run from the repository root:
 *   npm --prefix ui test
 */
import assert from "node:assert/strict";
import test from "node:test";

/**
 * Build a minimal document with the shell-bar elements the module touches.
 *
 * @returns {{ doc: object, appended: object[], avatar: object }}
 */
function fakeDocument() {
  const appended = [];
  const avatar = { attributes: {}, setAttribute(name, value) { this.attributes[name] = value; } };
  const elements = {
    "user-avatar": avatar,
    shellbar: { appendChild: (child) => appended.push(child) },
    "session-expired": { style: { display: "none" } }
  };
  const doc = {
    getElementById: (id) => elements[id] || null,
    createElement: (tag) => ({
      tag,
      attributes: {},
      setAttribute(name, value) { this.attributes[name] = value; },
      addEventListener() {}
    })
  };
  return { doc, appended, avatar };
}

/**
 * Run initUserSession with a stubbed GET /api/me response.
 *
 * @param {object} user Response body of /api/me.
 * @returns {Promise<{ appended: object[], avatar: object }>}
 */
async function runWith(user) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    headers: { get: () => null },
    text: async () => JSON.stringify(user)
  });
  try {
    const { initUserSession } = await import("../src/modules/user-session.js");
    const { doc, appended, avatar } = fakeDocument();
    await initUserSession(doc);
    return { appended, avatar };
  } finally {
    globalThis.fetch = originalFetch;
  }
}

test("initials come from the display name or the logon name", async () => {
  const { initialsOf } = await import("../src/modules/user-session.js");
  assert.equal(initialsOf("Jane Doe"), "JD");
  assert.equal(initialsOf("jane.doe@example.com"), "JD");
  assert.equal(initialsOf("local-developer"), "LD");
  assert.equal(initialsOf(""), "");
});

test("Sign Out is added only when the deployment signs users in", async () => {
  const signedIn = await runWith({
    user_id: "jane.doe@example.com",
    display_name: "Jane Doe",
    sign_in_required: true
  });
  assert.equal(signedIn.avatar.attributes.initials, "JD");
  assert.equal(signedIn.appended.length, 1);
  assert.equal(signedIn.appended[0].attributes.text, "Sign Out");

  const open = await runWith({ user_id: "public", display_name: "Public Visitor", sign_in_required: false });
  assert.equal(open.appended.length, 0);
});
