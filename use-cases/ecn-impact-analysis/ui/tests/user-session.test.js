/**
 * Tests for ui/src/modules/user-session.js: initials, the Sign Out navigation
 * and the single session-expired banner.
 *
 * Run from the repository root:
 *   npm --prefix ui test -- tests/user-session.test.js
 */
import { describe, expect, it } from "vitest";

import { buildProfilePopover, initialsFor, showSessionExpired } from "../src/modules/user-session.js";

describe("user session shell", () => {
  it("derives initials from names, emails and logon names", () => {
    expect(initialsFor("Jane Doe")).toBe("JD");
    expect(initialsFor("jane.doe@example.com")).toBe("JD");
    expect(initialsFor("")).toBe("?");
  });

  it("signs out through the approuter logout endpoint", () => {
    const visited = [];
    const popover = buildProfilePopover({ display_name: "Jane Doe", email: "jane.doe@example.com" }, (path) => visited.push(path));
    expect(popover.textContent).toContain("Jane Doe");
    expect(popover.textContent).toContain("jane.doe@example.com");
    popover.querySelector("#sign-out-button").click();
    expect(visited).toEqual(["/do/logout"]);
  });

  it("shows the session-expired banner only once", () => {
    const banner = document.createElement("div");
    banner.hidden = true;
    showSessionExpired(banner);
    showSessionExpired(banner);
    expect(banner.hidden).toBe(false);
    expect(banner.querySelectorAll("ui5-message-strip")).toHaveLength(1);
    expect(banner.textContent).toContain("session has expired");
  });
});
