/**
 * Zamiana twarzy dwóch osób przed kamerą — część bez przeglądarki (testowalna w Node: testy/zamiana.test.mjs).
 * Tu jest wszystko, co da się policzyć na liczbach: odczyt siatki twarzy, maska, liczba twarzy w kadrze,
 * dopasowanie pary do poprzedniej klatki, wygładzanie, odrzucanie złych trójkątów, współrzędne dla WebGL
 * i dopasowanie barwy. Kamera, model punktów twarzy i rysowanie są w tryb-zamiana.js.
 *
 * JAK DZIAŁA ZAMIANA (rozeznanie R3, 2026-12-01)
 *   MediaPipe Face Landmarker daje dla każdej twarzy 478 punktów (468 punktów siatki + 10 tęczówek).
 *   Kanoniczna siatka twarzy MediaPipe (canonical_face_model.obj) łączy 468 punktów w 898 trójkątów;
 *   numer wierzchołka w pliku = numer punktu z modelu. Każdy trójkąt twarzy A jest przenoszony na ten
 *   sam trójkąt twarzy B (i odwrotnie) — karta graficzna rozciąga obraz liniowo w obrębie trójkąta,
 *   więc oczy, nos i usta źródła trafiają na oczy, nos i usta celu. Obie zamiany (A→B i B→A) biorą
 *   obraz z tej samej, jednej klatki.
 *
 * POCHODZENIE
 *   Siatka: google-ai-edge/mediapipe, mediapipe/modules/face_geometry/data/canonical_face_model.obj
 *   (commit 8317ba78778738ba90a521e7e4580a2ba0129c81, Apache-2.0 — tekst: LICENSE-mediapipe.txt); plik jest
 *   pobierany przez uruchom-przegladarka.sh, nie jest częścią repozytorium. Numery punktów obrysu twarzy,
 *   wewnętrznego obrysu ust i obrysu oczu są przepisane ze stałych FACE_LANDMARKS_FACE_OVAL, _LIPS,
 *   _LEFT_EYE i _RIGHT_EYE biblioteki @mediapipe/tasks-vision 1.2.3 (Apache-2.0); testy sprawdzają je
 *   z samą siatką. Reszta (maska, para, wygładzanie, progi, barwa) jest napisana tu, 2026-12-04.
 *
 * GRANICE (decyzja właściciela „A”, 2026-12-01)
 *   Efekt tylko przy dokładnie dwóch twarzach; 0–1 i 3+ twarzy, niepewne dopasowanie albo zły kąt →
 *   zwykły obraz. Źródłem są wyłącznie bieżące klatki kamery w pamięci.
 */

export const MESH_VERTICES = 468;
export const MESH_TRIANGLES = 898;

// obrys twarzy (FACE_LANDMARKS_FACE_OVAL, w kolejności wokół twarzy) = brzeg siatki
export const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
  150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
// wewnętrzny obrys warg (część FACE_LANDMARKS_LIPS) — wnętrze ust celu zostaje nietknięte
export const MOUTH_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415];
// obrys oczu (FACE_LANDMARKS_LEFT_EYE / _RIGHT_EYE) — oczy celu zostają nietknięte
export const LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398];
export const RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173];
// punkty na policzkach, wokół których mierzona jest barwa skóry (po trzy na policzek)
export const CHEEK_SAMPLES = [50, 101, 205, 280, 330, 425];
const NOSE_TIP = 1;
const LEFT_EDGE = 234; // skrajny punkt obrysu po stronie prawego oka osoby
const RIGHT_EDGE = 454;

export const TEXTS = {
  title: "Zamiana twarzy",
  needTwo: "Potrzebne są dwie osoby",
  tooMany: "W kadrze mogą być tylko dwie osoby",
  faceForward: "Ustawcie twarze przodem do kamery",
  swapped: "Twarze zamienione",
  waiting: "Łączę twarze",
};

export const SETTINGS = {
  feather: 0.14, // szerokość wygaszania maski od obrysu do środka, jako część szerokości twarzy
  holeEdgeAlpha: 0.5, // krycie na obrysie ust i oczu (miękkie przejście do nietkniętego wnętrza)
  stableFrames: 3, // tyle kolejnych dobrych klatek z parą, zanim efekt się włączy
  minSmoothing: 0.45, // udział nowej klatki przy nieruchomej twarzy (1 = bez wygładzania)
  fastMotion: 0.08, // przesunięcie środka twarzy (część jej rozmiaru na klatkę), od którego wygładzania nie ma
  newPairJump: 0.8, // przesunięcie większe niż tyle rozmiarów twarzy = to nowa para, nie ruch
  ambiguity: 0.35, // dwa sposoby przypisania różnią się mniej niż tyle rozmiarów twarzy → niejednoznacznie
  minTurn: 0.4, // stosunek odległości nos–brzegi obrysu poniżej tego = twarz z profilu
  maxSizeRatio: 2.2, // jedna twarz większa od drugiej więcej niż tyle razy → zbyt duże rozciąganie
  minTriangleArea: 0.25, // px²; mniejsze trójkąty są pomijane (znikome pole)
  maxRejected: 0.12, // więcej odrzuconych trójkątów niż ta część siatki → dopasowanie niepewne
  lumaGain: [0.6, 1.6], // granice wyrównania jasności
  chromaGain: [0.9, 1.1], // granice korekty barwy (delikatna)
  colorSmoothing: 0.3, // udział nowego pomiaru barwy
};

/** Odczyt pliku OBJ siatki: wierzchołki (x, y, z) i trójkąty (numery od 0; z „f a/b c/d e/f” liczy się a). */
export function parseObj(text) {
  const vertices = [];
  const triangles = [];
  for (const line of text.split("\n")) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === "v") vertices.push(Number(parts[1]), Number(parts[2]), Number(parts[3]));
    else if (parts[0] === "f") {
      if (parts.length !== 4) throw new Error(`siatka: ściana nie jest trójkątem: ${line}`);
      for (const segment of parts.slice(1)) triangles.push(Number.parseInt(segment.split("/")[0], 10) - 1);
    }
  }
  const vertexCount = vertices.length / 3;
  if (vertices.some((value) => !Number.isFinite(value))) throw new Error("siatka: zły wierzchołek");
  if (triangles.some((index) => !Number.isInteger(index) || index < 0 || index >= vertexCount)) {
    throw new Error("siatka: numer wierzchołka poza zakresem");
  }
  return { vertices: Float32Array.from(vertices), triangles: Uint16Array.from(triangles), vertexCount };
}

/** Krawędzie należące do jednego trójkąta = brzeg siatki; zwraca zbiór wierzchołków brzegu i odcinki. */
export function meshBoundary(triangles) {
  const uses = new Map();
  for (let t = 0; t < triangles.length; t += 3) {
    for (let k = 0; k < 3; k += 1) {
      const a = triangles[t + k];
      const b = triangles[t + ((k + 1) % 3)];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  const edges = [];
  for (const [key, count] of uses) if (count === 1) edges.push(key.split(",").map(Number));
  return { vertices: new Set(edges.flat()), edges };
}

function distanceToSegment(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const length2 = dx * dx + dy * dy;
  const t = length2 > 0 ? Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / length2)) : 0;
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function smoothstep(edge0, edge1, x) {
  const t = Math.min(1, Math.max(0, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Siatka gotowa do rysowania: trójkąty bez wnętrza ust i oczu (tam zostaje obraz osoby docelowej)
 * i krycie każdego wierzchołka (maska): 0 na obrysie twarzy, rośnie do 1 w pasie o szerokości
 * `feather` szerokości twarzy (odległość liczona na siatce kanonicznej, w płaszczyźnie x–y), a na
 * obrysie ust i oczu ograniczone do `holeEdgeAlpha`, żeby brzeg nietkniętego wnętrza był miękki.
 */
export function prepareMesh(obj, settings = SETTINGS) {
  const { vertices, triangles, vertexCount } = obj;
  if (vertexCount !== MESH_VERTICES || triangles.length !== MESH_TRIANGLES * 3) {
    throw new Error(`siatka: oczekiwano ${MESH_VERTICES} wierzchołków i ${MESH_TRIANGLES} trójkątów`);
  }
  const holes = [new Set(MOUTH_INNER), new Set(LEFT_EYE), new Set(RIGHT_EYE)];
  const kept = [];
  let removed = 0;
  for (let t = 0; t < triangles.length; t += 3) {
    const tri = [triangles[t], triangles[t + 1], triangles[t + 2]];
    if (holes.some((hole) => tri.every((index) => hole.has(index)))) removed += 1;
    else kept.push(...tri);
  }

  const boundary = meshBoundary(triangles);
  let minX = Infinity;
  let maxX = -Infinity;
  for (let i = 0; i < vertexCount; i += 1) {
    minX = Math.min(minX, vertices[3 * i]);
    maxX = Math.max(maxX, vertices[3 * i]);
  }
  const width = maxX - minX;
  const alpha = new Float32Array(vertexCount);
  const holeEdge = new Set([...MOUTH_INNER, ...LEFT_EYE, ...RIGHT_EYE]);
  for (let i = 0; i < vertexCount; i += 1) {
    const px = vertices[3 * i];
    const py = vertices[3 * i + 1];
    let distance = Infinity;
    for (const [a, b] of boundary.edges) {
      distance = Math.min(
        distance,
        distanceToSegment(px, py, vertices[3 * a], vertices[3 * a + 1], vertices[3 * b], vertices[3 * b + 1]),
      );
    }
    alpha[i] = boundary.vertices.has(i) ? 0 : smoothstep(0, settings.feather, distance / width);
    if (holeEdge.has(i)) alpha[i] = Math.min(alpha[i], settings.holeEdgeAlpha);
  }
  return { triangles: Uint16Array.from(kept), alpha, removed, boundary: boundary.vertices };
}

/** Punkty twarzy (0–1, jak z modelu) → piksele klatki; tylko 468 punktów siatki, bez tęczówek. Bez odbicia. */
export function toPixels(landmarks, width, height) {
  const points = new Float32Array(MESH_VERTICES * 2);
  for (let i = 0; i < MESH_VERTICES; i += 1) {
    points[2 * i] = landmarks[i].x * width;
    points[2 * i + 1] = landmarks[i].y * height;
  }
  return points;
}

/** Środek i rozmiar twarzy z obrysu (rozmiar = dłuższy bok prostokąta obejmującego obrys). */
export function faceBox(points) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const i of FACE_OVAL) {
    minX = Math.min(minX, points[2 * i]);
    maxX = Math.max(maxX, points[2 * i]);
    minY = Math.min(minY, points[2 * i + 1]);
    maxY = Math.max(maxY, points[2 * i + 1]);
  }
  return { minX, minY, maxX, maxY, cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, size: Math.max(maxX - minX, maxY - minY) };
}

/** Ile twarzy w kadrze → czy efekt w ogóle wchodzi w grę i jaki napis pokazać. */
export function faceCountStatus(count) {
  if (count < 2) return { status: "za-malo", hint: TEXTS.needTwo };
  if (count > 2) return { status: "za-duzo", hint: TEXTS.tooMany };
  return { status: "para", hint: "" };
}

function point(points, i) {
  return [points[2 * i], points[2 * i + 1]];
}

/** Twarz z profilu: nos dużo bliżej jednego brzegu obrysu niż drugiego (odporne na przechylenie głowy). */
export function turnRatio(points) {
  const [nx, ny] = point(points, NOSE_TIP);
  const [lx, ly] = point(points, LEFT_EDGE);
  const [rx, ry] = point(points, RIGHT_EDGE);
  const left = Math.hypot(nx - lx, ny - ly);
  const right = Math.hypot(nx - rx, ny - ry);
  return Math.max(left, right) > 0 ? Math.min(left, right) / Math.max(left, right) : 0;
}

/** Cały obrys twarzy w kadrze (brzeg kadru nie przecina twarzy). */
export function ovalInside(points, width, height) {
  return FACE_OVAL.every((i) => {
    const [x, y] = point(points, i);
    return x >= 0 && x <= width && y >= 0 && y <= height;
  });
}

function boxesOverlap(a, b) {
  return a.minX < b.maxX && b.minX < a.maxX && a.minY < b.maxY && b.minY < a.maxY;
}

/**
 * Czy z tej pary da się zrobić naturalną zamianę: obie twarze przodem, w całości w kadrze,
 * nie nachodzą na siebie i nie różnią się za bardzo wielkością. Zwraca powód odrzucenia albo null.
 */
export function pairProblem(a, b, width, height, settings = SETTINGS) {
  for (const points of [a, b]) {
    if (!ovalInside(points, width, height)) return "brzeg-kadru";
    if (turnRatio(points) < settings.minTurn) return "profil";
  }
  const boxA = faceBox(a);
  const boxB = faceBox(b);
  if (boxesOverlap(boxA, boxB)) return "nachodza";
  if (Math.max(boxA.size, boxB.size) > settings.maxSizeRatio * Math.min(boxA.size, boxB.size)) return "rozmiar";
  return null;
}

export function signedArea(points, i, j, k) {
  const [ax, ay] = point(points, i);
  const [bx, by] = point(points, j);
  const [cx, cy] = point(points, k);
  return ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2;
}

/**
 * Trójkąty do przeniesienia z twarzy źródłowej na docelową. Pomijane: znikome pole (w źródle albo
 * w celu), trójkąt odwrócony w jednej twarzy względem drugiej (zagięcie siatki przy obrocie głowy)
 * i trójkąt, którego wierzchołek wychodzi poza klatkę. Zapisuje numery do `out` (bufor wielokrotnego
 * użytku) i zwraca, ile liczb zapisano oraz ile trójkątów odrzucono.
 */
export function selectTriangles(triangles, source, target, width, height, out, settings = SETTINGS) {
  let count = 0;
  let rejected = 0;
  const inside = (points, i) => {
    const x = points[2 * i];
    const y = points[2 * i + 1];
    return x >= 0 && x <= width && y >= 0 && y <= height;
  };
  for (let t = 0; t < triangles.length; t += 3) {
    const i = triangles[t];
    const j = triangles[t + 1];
    const k = triangles[t + 2];
    const fromArea = signedArea(source, i, j, k);
    const toArea = signedArea(target, i, j, k);
    const ok =
      Math.abs(fromArea) >= settings.minTriangleArea &&
      Math.abs(toArea) >= settings.minTriangleArea &&
      Math.sign(fromArea) === Math.sign(toArea) &&
      [i, j, k].every((index) => inside(source, index) && inside(target, index));
    if (ok) {
      out[count] = i;
      out[count + 1] = j;
      out[count + 2] = k;
      count += 3;
    } else rejected += 1;
  }
  return { count, rejected };
}

/**
 * Wierzchołki dla WebGL, po 5 liczb: położenie na ekranie (przestrzeń obcinania −1…1) z twarzy
 * docelowej, miejsce w teksturze klatki (0–1) z twarzy źródłowej i krycie z maski.
 * Bez odbicia lustrzanego: klatka, tekstura i rysunek są w układzie kamery, a odbija je raz CSS
 * (#obraz w styl.css) — tak samo jak obraz z kamery pod spodem.
 */
export function fillVertices(source, target, alpha, width, height, out) {
  for (let i = 0; i < MESH_VERTICES; i += 1) {
    out[5 * i] = (2 * target[2 * i]) / width - 1;
    out[5 * i + 1] = 1 - (2 * target[2 * i + 1]) / height;
    out[5 * i + 2] = source[2 * i] / width;
    out[5 * i + 3] = source[2 * i + 1] / height;
    out[5 * i + 4] = alpha[i];
  }
  return out;
}

/** Bufory wielokrotnego użytku dla dwóch kierunków (A→B i B→A): wierzchołki i numery trójkątów. */
export function createSwapBuffers() {
  return {
    vertices: [new Float32Array(MESH_VERTICES * 5), new Float32Array(MESH_VERTICES * 5)],
    indices: [new Uint16Array(MESH_TRIANGLES * 3), new Uint16Array(MESH_TRIANGLES * 3)],
  };
}

/**
 * Obie zamiany z jednej klatki: kierunek 0 rysuje twarz A w miejscu B, kierunek 1 — B w miejscu A.
 * ok = false, gdy w którymś kierunku odrzucono więcej niż `maxRejected` trójkątów siatki (dopasowanie
 * niepewne — wtedy zwykły obraz).
 */
export function buildSwap(mesh, [a, b], width, height, buffers, settings = SETTINGS) {
  const directions = [
    [a, b],
    [b, a],
  ].map(([source, target], n) => {
    const { count, rejected } = selectTriangles(mesh.triangles, source, target, width, height, buffers.indices[n], settings);
    fillVertices(source, target, mesh.alpha, width, height, buffers.vertices[n]);
    return { vertices: buffers.vertices[n], indices: buffers.indices[n], count, rejected };
  });
  const total = mesh.triangles.length / 3;
  const rejectedShare = Math.max(directions[0].rejected, directions[1].rejected) / total;
  return { ok: rejectedShare <= settings.maxRejected, directions, rejectedShare };
}

/**
 * Punkt p wewnątrz trójkąta celu → odpowiadający mu punkt w trójkącie źródła (współrzędne
 * barycentryczne). Tak samo przelicza karta graficzna przy rysowaniu trójkąta; tu do testów
 * i do oceny rozciągnięcia.
 */
export function mapPoint(fromTriangle, toTriangle, p) {
  const [[ax, ay], [bx, by], [cx, cy]] = fromTriangle;
  const det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
  const u = ((p[0] - ax) * (cy - ay) - (cx - ax) * (p[1] - ay)) / det;
  const v = ((bx - ax) * (p[1] - ay) - (p[0] - ax) * (by - ay)) / det;
  const w = 1 - u - v;
  const [[sx, sy], [tx, ty], [qx, qy]] = toTriangle;
  return [w * sx + u * tx + v * qx, w * sy + u * ty + v * qy];
}

/**
 * Para twarzy z klatki na klatkę: kolejność według poprzedniej klatki (najbliższe środki — bez
 * rozpoznawania, kto jest kim), wygładzanie położenia każdej twarzy osobno (słabsze przy szybkim
 * ruchu), włączenie efektu po `stableFrames` dobrych klatkach i wyłączenie od razu, gdy para znika,
 * przybywa trzecia twarz, przypisanie jest niejednoznaczne albo para nie nadaje się do zamiany.
 */
export class PairTracker {
  constructor(settings = SETTINGS) {
    this.settings = settings;
    this.reset();
  }

  reset() {
    this.pair = null; // [A, B] — wygładzone punkty
    this.stable = 0;
  }

  get active() {
    return this.pair !== null && this.stable >= this.settings.stableFrames;
  }

  /** faces: tablica punktów (toPixels) z bieżącej klatki. Zwraca { status, hint, pair, problem }. */
  update(faces, width, height) {
    const counted = faceCountStatus(faces.length);
    if (counted.status !== "para") {
      this.reset();
      return { ...counted, pair: null, problem: null };
    }
    const [first, second] = faces;
    const boxes = [faceBox(first), faceBox(second)];
    const size = (boxes[0].size + boxes[1].size) / 2;
    let ordered;
    let problem = null;
    if (this.pair) {
      const previous = this.pair.map(faceBox);
      const distance = (box, prev) => Math.hypot(box.cx - prev.cx, box.cy - prev.cy);
      const straight = distance(boxes[0], previous[0]) + distance(boxes[1], previous[1]);
      const swapped = distance(boxes[0], previous[1]) + distance(boxes[1], previous[0]);
      ordered = swapped < straight ? [second, first] : [first, second];
      const best = Math.min(straight, swapped);
      if (best > 2 * this.settings.newPairJump * size) {
        this.pair = null; // twarze przeskoczyły — nowa para, liczenie dobrych klatek od nowa
        this.stable = 0;
      } else if (Math.abs(straight - swapped) < this.settings.ambiguity * size) {
        problem = "niejednoznaczne";
      }
    }
    if (!this.pair) ordered = boxes[0].cx <= boxes[1].cx ? [first, second] : [second, first];

    const smoothed = this.pair ? ordered.map((points, n) => this.smooth(this.pair[n], points)) : ordered;
    problem ??= pairProblem(smoothed[0], smoothed[1], width, height, this.settings);
    if (problem) {
      this.reset();
      return { status: "niepewne", hint: TEXTS.faceForward, pair: null, problem };
    }
    this.pair = smoothed;
    this.stable += 1;
    return this.active
      ? { status: "dziala", hint: TEXTS.swapped, pair: this.pair, problem: null }
      : { status: "czeka", hint: TEXTS.waiting, pair: null, problem: null };
  }

  /**
   * Wygładzanie jednej twarzy: im szybszy ruch (przesunięcie środka albo zmiana rozmiaru, względem
   * rozmiaru twarzy), tym większy udział nowej klatki.
   */
  smooth(previous, current) {
    const before = faceBox(previous);
    const now = faceBox(current);
    const shift = Math.max(Math.hypot(now.cx - before.cx, now.cy - before.cy), Math.abs(now.size - before.size));
    const motion = shift / Math.max(now.size, 1);
    const { minSmoothing, fastMotion } = this.settings;
    const weight = Math.min(1, minSmoothing + (1 - minSmoothing) * (motion / fastMotion));
    const out = new Float32Array(current.length);
    for (let i = 0; i < current.length; i += 1) out[i] = previous[i] + weight * (current[i] - previous[i]);
    return out;
  }
}

/** Średni kolor (r, g, b) koła o promieniu r wokół (cx, cy) na pikselach RGBA; null, gdy koło poza klatką. */
export function patchMean(pixels, width, height, cx, cy, radius) {
  let r = 0;
  let g = 0;
  let b = 0;
  let n = 0;
  const x0 = Math.max(0, Math.floor(cx - radius));
  const x1 = Math.min(width - 1, Math.ceil(cx + radius));
  const y0 = Math.max(0, Math.floor(cy - radius));
  const y1 = Math.min(height - 1, Math.ceil(cy + radius));
  for (let y = y0; y <= y1; y += 1) {
    for (let x = x0; x <= x1; x += 1) {
      if ((x - cx) ** 2 + (y - cy) ** 2 > radius * radius) continue;
      const offset = 4 * (y * width + x);
      r += pixels[offset];
      g += pixels[offset + 1];
      b += pixels[offset + 2];
      n += 1;
    }
  }
  return n > 0 ? [r / n, g / n, b / n] : null;
}

function median(values) {
  const sorted = [...values].sort((x, y) => x - y);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Barwa skóry twarzy: mediana (osobno dla r, g, b) średnich z kół wokół punktów na policzkach.
 * `scale` przelicza piksele klatki na piksele zmniejszonej kopii, z której czytane są kolory.
 */
export function skinColor(pixels, width, height, points, scale) {
  const radius = Math.max(1.5, faceBox(points).size * scale * 0.035);
  const samples = CHEEK_SAMPLES.map((i) =>
    patchMean(pixels, width, height, points[2 * i] * scale, points[2 * i + 1] * scale, radius),
  ).filter(Boolean);
  if (samples.length === 0) return null;
  return [0, 1, 2].map((channel) => median(samples.map((sample) => sample[channel])));
}

const luma = ([r, g, b]) => 0.299 * r + 0.587 * g + 0.114 * b;
const clamp = (value, [low, high]) => Math.min(high, Math.max(low, value));

/**
 * Mnożniki (r, g, b) dla obrazu przenoszonego ze źródła na cel: wyrównanie jasności (w granicach
 * `lumaGain`) i delikatna korekta barwy (każdy kanał względem jasności, w granicach `chromaGain`).
 */
export function colorGain(sourceColor, targetColor, settings = SETTINGS) {
  if (!sourceColor || !targetColor) return [1, 1, 1];
  const sourceLuma = luma(sourceColor);
  const targetLuma = luma(targetColor);
  if (sourceLuma < 8 || targetLuma < 8) return [1, 1, 1];
  const lumaGain = clamp(targetLuma / sourceLuma, settings.lumaGain);
  return [0, 1, 2].map((channel) => {
    const chroma = (targetColor[channel] + 1) / targetLuma / ((sourceColor[channel] + 1) / sourceLuma);
    return lumaGain * clamp(chroma, settings.chromaGain);
  });
}

/** Wygładzanie mnożników barwy w czasie; bez poprzedniego pomiaru — od razu nowy. */
export function smoothGain(previous, next, settings = SETTINGS) {
  if (!previous) return next.slice();
  return previous.map((value, channel) => value + settings.colorSmoothing * (next[channel] - value));
}
