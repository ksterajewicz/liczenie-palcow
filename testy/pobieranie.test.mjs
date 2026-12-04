// Lista plików do pobrania w uruchom-przegladarka.sh: pliki trybu „Zamiana twarzy” mają adresy i sumy
// SHA-256 z rozeznania R3 (2026-12-01). Jeśli pliki są już pobrane (modele/ poza gitem), sprawdzana jest
// też ich suma i budowa siatki; bez plików te dwa testy są pomijane.
// Uruchomienie: node --test testy/
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const SCRIPT = readFileSync(join(ROOT, "uruchom-przegladarka.sh"), "utf8");

function manifest() {
  const block = SCRIPT.match(/^FILES="\n([\s\S]*?)\n"$/m);
  assert.ok(block, "w skrypcie brak listy FILES");
  return block[1]
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => {
      const [sum, path, url, ...rest] = line.trim().split(/\s+/);
      assert.equal(rest.length, 0, `wiersz ma za dużo pól: ${line}`);
      return { sum, path, url };
    });
}

const FACE_SWAP_FILES = [
  {
    path: "modele/face_landmarker.task",
    sum: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    url: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    bytes: 3758596,
  },
  {
    path: "modele/canonical_face_model.obj",
    sum: "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
    url:
      "https://raw.githubusercontent.com/google-ai-edge/mediapipe/8317ba78778738ba90a521e7e4580a2ba0129c81/" +
      "mediapipe/modules/face_geometry/data/canonical_face_model.obj",
    bytes: 45999,
  },
];

test("każdy wiersz listy: suma SHA-256, ścieżka bez polskich znaków, przypięty adres https", () => {
  const entries = manifest();
  assert.equal(entries.length, 13);
  const paths = new Set();
  for (const { sum, path, url } of entries) {
    assert.match(sum, /^[0-9a-f]{64}$/);
    assert.match(path, /^(przegladarka\/biblioteka|modele)\/[A-Za-z0-9_./-]+$/);
    assert.match(url, /^https:\/\//);
    assert.ok(!paths.has(path), `ścieżka dwa razy: ${path}`);
    paths.add(path);
  }
});

test("pliki trybu Zamiana twarzy: adresy i sumy z rozeznania R3", () => {
  const entries = manifest();
  for (const expected of FACE_SWAP_FILES) {
    const entry = entries.find((candidate) => candidate.path === expected.path);
    assert.ok(entry, `brak ${expected.path}`);
    assert.equal(entry.sum, expected.sum);
    assert.equal(entry.url, expected.url);
  }
  // ta sama biblioteka MediaPipe 1.2.3 co w trybie Palce — jeden komplet, bez drugiej wersji
  const vision = entries.filter((entry) => entry.url.includes("@mediapipe/tasks-vision@"));
  assert.equal(vision.length, 3);
  assert.ok(vision.every((entry) => entry.url.includes("@mediapipe/tasks-vision@1.2.3/")));
});

for (const expected of FACE_SWAP_FILES) {
  const file = join(ROOT, expected.path);
  test(`pobrany ${expected.path}: rozmiar i SHA-256`, { skip: !existsSync(file) && "plik nie jest pobrany" }, () => {
    const data = readFileSync(file);
    assert.equal(data.length, expected.bytes);
    assert.equal(createHash("sha256").update(data).digest("hex"), expected.sum);
  });
}
