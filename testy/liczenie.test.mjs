// Test modułu liczenia wersji w przeglądarce (przegladarka/liczenie.js) bez przeglądarki:
//     node --test testy/
// Punkty dłoni z 6 zdjęć testowych (zwykłych i w odbiciu lustrzanym) wyliczył MediaPipe w Pythonie
// (testy/zapisz_punkty.py, ten sam detektor co liczenie_palcow.py) — JS ma dać tę samą liczbę
// co Python i liczbę oczekiwaną dla zdjęcia (testy/ZRODLA.md).
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { CountSmoother, countFingers, fingersUp } from "../przegladarka/liczenie.js";

const POINTS_DIR = new URL("./punkty/", import.meta.url);
const EXPECTED = {
  "flickr_dwie_piesci.jpg": 0,
  "google_pointing_up.jpg": 1,
  "google_thumbs_up.jpg": 1,
  "google_victory.jpg": 2,
  "commons_cztery_palce.jpg": 4,
  "commons_dlon_otwarta.jpg": 5,
};

const cases = readdirSync(POINTS_DIR)
  .filter((f) => f.endsWith(".json"))
  .map((f) => JSON.parse(readFileSync(new URL(f, POINTS_DIR), "utf8")));

test("są punkty dla wszystkich 6 zdjęć", () => {
  assert.deepEqual(cases.map((c) => c.image).sort(), Object.keys(EXPECTED).sort());
});

for (const c of cases) {
  for (const variant of ["normal", "mirrored"]) {
    test(`${c.image} (${variant === "normal" ? "zwykłe" : "lustro"}) → ${EXPECTED[c.image]}`, () => {
      const { hands, python_count: pythonCount } = c[variant];
      assert.equal(c.expected, EXPECTED[c.image]);
      assert.equal(countFingers(hands, c.width, c.height), pythonCount, "JS ≠ Python");
      assert.equal(pythonCount, c.expected, "Python ≠ oczekiwane");
    });
  }

  test(`${c.image}: punkty odbite w JS (x → 1 − x) dają tę samą liczbę`, () => {
    const flipped = c.normal.hands.map((hand) => hand.map((p) => ({ ...p, x: 1 - p.x })));
    assert.equal(countFingers(flipped, c.width, c.height), c.expected);
  });
}

test("brak dłoni → 0", () => {
  assert.equal(countFingers([], 640, 480), 0);
  assert.equal(countFingers(undefined, 640, 480), 0);
});

test("najwyżej dwie dłonie (0–10)", () => {
  const c = cases.find((x) => x.image === "commons_dlon_otwarta.jpg");
  const open = c.normal.hands[0];
  assert.deepEqual(fingersUp(open, c.width, c.height), [1, 1, 1, 1, 1]);
  assert.equal(countFingers([open, open, open], c.width, c.height), 10);
});

test("wygładzanie: pojedyncza zła klatka nie zmienia liczby, zmiana po 3 klatkach", () => {
  const s = new CountSmoother(5);
  assert.deepEqual([5, 5, 5, 5, 2, 5, 5].map((v) => s.push(v)), [5, 5, 5, 5, 5, 5, 5]);
  const t = new CountSmoother(5);
  assert.deepEqual([3, 3, 3, 3, 3, 0, 0, 0].map((v) => t.push(v)), [3, 3, 3, 3, 3, 3, 3, 0]);
  const u = new CountSmoother(5);
  assert.deepEqual([0, 4, 2].map((v) => u.push(v)), [0, 0, 0], "remis — zostaje dotychczasowa");
  assert.deepEqual([4, 2].map((v) => u.push(v)), [4, 4], "4 ma większość, potem remis 4 i 2 → zostaje 4");
});
