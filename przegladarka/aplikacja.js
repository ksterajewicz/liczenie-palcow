/**
 * Kamera w przeglądarce z trybami: „Palce” (liczba wyprostowanych palców), „Emocje” (mina z twarzy)
 * „Zamiana twarzy” (dwie osoby z zamienionymi twarzami) i „Cyfry” (odczyt śladu palca).
 * Ten plik to część wspólna: kamera, przełącznik trybów, komunikaty i pętla, która podaje klatki
 * aktywnemu trybowi. Każdy tryb jest osobnym modułem (tryb-palce.js, tryb-emocje.js,
 * tryb-zamiana.js, tryb-cyfry.js) i tylko aktywny tryb liczy; biblioteka i model trybu wczytują się przy pierwszym
 * wejściu w ten tryb.
 *
 * POCHODZENIE
 *   Obsługa kamery i pętla klatek pochodzą z oficjalnego przykładu MediaPipe Hand Landmarker dla web
 *   (https://github.com/google-ai-edge/mediapipe-samples-web, commit 776b1878bd972de5ec85f96a4588cba840f5a1cc,
 *   src/components/base-vision-task.ts; Copyright 2026 The MediaPipe Authors, Apache-2.0 — tekst:
 *   LICENSE-mediapipe.txt): pętla requestAnimationFrame, która pomija klatkę już policzoną.
 *   Reszta przykładu (model dłoni, rysowanie) jest w tryb-palce.js, tam też lista zmian.
 *   Przełącznik trybów, komunikaty po polsku i leniwe wczytywanie trybów są dopisane (2026-12-02);
 *   tryb „Zamiana twarzy” i komunikat o przyczynie błędu wczytania podany przez tryb — 2026-12-04.
 *
 * JAK DOŁOŻYĆ TRYB
 *   1. Nowy plik tryb-<nazwa>.js z funkcją createMode(stage), która zwraca obiekt:
 *        load()               przy pierwszym wejściu w tryb: biblioteka i model (Promise; błąd = brak plików —
 *                             wtedy load() będzie wołane jeszcze raz przy następnej próbie; błąd z polem
 *                             userMessage = { title, text } pokazuje tę przyczynę zamiast „Brak plików”,
 *                             a pole state ustawia data-stan, np. "blad-webgl")
 *        start() / stop()     tryb zaczyna / przestaje być aktywny (własny odczyt, czyszczenie rysunku)
 *        analyze(video, now)  jedna klatka z kamery; zwraca wynik albo Promise wyniku
 *        show(result)         pokazanie wyniku; wołane tylko, gdy tryb nadal jest aktywny
 *        minInterval          najmniejszy odstęp między analizami w ms (0 = każda nowa klatka)
 *        engine               po load(): na czym liczy, np. "GPU" (trafia do atrybutu data-silnik)
 *      stage = { video, frame (ramka obrazu), overlay (płótno odbijane razem z obrazem),
 *      readout (miejsce na odczyt w lewym dolnym rogu) }.
 *   2. Wpis w MODES niżej: nazwa na przycisku, klawisz, tekst ładowania, import modułu.
 *   3. Pliki biblioteki i modelu dopisane do listy w uruchom-przegladarka.sh (adres i suma SHA-256).
 */

const MODES = [
  { id: "palce", label: "Palce", key: "1", loading: "Wczytuję model dłoni", load: () => import("./tryb-palce.js") },
  { id: "emocje", label: "Emocje", key: "2", loading: "Wczytuję model emocji", load: () => import("./tryb-emocje.js") },
  {
    id: "zamiana",
    label: "Zamiana twarzy",
    key: "3",
    loading: "Wczytuję model twarzy",
    load: () => import("./tryb-zamiana.js"),
  },
  {
    id: "cyfry",
    label: "Cyfry",
    key: "4",
    loading: "Wczytuję modele dłoni i cyfr",
    load: () => import("./tryb-cyfry.js"),
  },
];
const STORAGE_KEY = "tryb";

const video = document.getElementById("kamera");
const overlay = document.getElementById("punkty");
const frame = document.getElementById("ramka");
const switcher = document.getElementById("tryby");
const readout = document.getElementById("odczyt");
const loadingEl = document.getElementById("ladowanie");
const messageEl = document.getElementById("komunikat");
const stage = { video, frame, overlay, readout };

let cameraReady = false;
let selected = null; // wybrany wpis z MODES
let active = null; // tryb, który teraz dostaje klatki (wczytany i uruchomiony)
let busy = false; // trwa analiza klatki
let lastVideoTime = -1;
let lastAnalysisStart = 0;

function setState(state) {
  document.body.dataset.stan = state;
}

/** Komunikat: tytuł, akapity, opcjonalnie kroki (lista numerowana) i jeden przycisk. */
function showMessage({ title, text = [], steps = [], after = [], action = null }) {
  messageEl.replaceChildren();
  const heading = document.createElement("h1");
  heading.textContent = title;
  messageEl.append(heading);
  const paragraph = (line) => {
    const p = document.createElement("p");
    p.textContent = line;
    messageEl.append(p);
  };
  text.forEach(paragraph);
  if (steps.length > 0) {
    const list = document.createElement("ol");
    for (const step of steps) {
      const item = document.createElement("li");
      item.textContent = step;
      list.append(item);
    }
    messageEl.append(list);
  }
  after.forEach(paragraph);
  if (action) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = action.label;
    button.addEventListener("click", action.run);
    messageEl.append(button);
  }
  messageEl.hidden = false;
}

function hideMessage() {
  messageEl.hidden = true;
}

function showLoading(text) {
  loadingEl.firstElementChild.textContent = text;
  loadingEl.hidden = false;
}

function hideLoading() {
  loadingEl.hidden = true;
}

function clearOverlay() {
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
}

const RETRY = { label: "Spróbuj ponownie", run: () => startCameraAndMode() };

function cameraErrorMessage(err) {
  switch (err?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return {
        title: "Dostęp do kamery jest zablokowany",
        steps: [
          "Kliknij ikonę po lewej stronie paska adresu (kłódka albo przekreślona kamera).",
          "Przy pozycji Kamera wybierz „Zezwalaj”.",
          "Wróć tutaj i wybierz „Spróbuj ponownie”.",
        ],
        after: [
          "Jeśli tej pozycji tam nie ma: wpisz w pasku adresu brave://settings/content/camera " +
            "(w Chromium chrome://settings/content/camera), usuń ten adres z listy „Nie zezwalaj” i wróć tutaj.",
        ],
        action: RETRY,
      };
    case "NotFoundError":
    case "OverconstrainedError":
      return {
        title: "Nie znaleziono kamery",
        text: [
          "Przeglądarka nie widzi żadnej kamery. Sprawdź, czy kamera jest podłączona i włączona. " +
            "Niektóre laptopy mają przełącznik, zasłonkę albo klawisz Fn, który ją wyłącza.",
        ],
        action: RETRY,
      };
    case "NotReadableError":
    case "AbortError":
      return {
        title: "Kamera jest zajęta",
        text: [
          "Kamery używa inny program albo inna karta przeglądarki, na przykład wideorozmowa albo " +
            "wersja w Pythonie (./uruchom.sh). Zamknij go i spróbuj ponownie.",
        ],
        action: RETRY,
      };
    default:
      return {
        title: "Nie udało się uruchomić kamery",
        text: [`Błąd przeglądarki: ${err?.name ?? ""} ${err?.message ?? err}`],
        action: RETRY,
      };
  }
}

function cameraLost() {
  cameraReady = false;
  delete document.body.dataset.kamera;
  if (active) {
    active.stop();
    active = null;
  }
  hideLoading();
  setState("blad-kamera");
  showMessage({
    title: "Kamera przestała podawać obraz",
    text: ["Kamera została odłączona albo przejął ją inny program."],
    action: RETRY,
  });
}

function updateFrameRatio() {
  if (video.videoWidth && video.videoHeight) {
    frame.style.setProperty("--proporcje", String(video.videoWidth / video.videoHeight));
  }
}

video.addEventListener("resize", updateFrameRatio);

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  video.srcObject = stream;
  for (const track of stream.getVideoTracks()) track.addEventListener("ended", cameraLost);
  await new Promise((resolve) => {
    if (video.readyState >= 2) resolve();
    else video.addEventListener("loadeddata", resolve, { once: true });
  });
  await video.play();
  updateFrameRatio();
}

async function startCameraAndMode() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setState("blad-adres");
    showMessage({
      title: "Kamera działa tylko pod adresem localhost",
      text: [
        `Ta strona jest otwarta jako ${location.origin}. Przeglądarka daje dostęp do kamery tylko pod adresem ` +
          "http://localhost albo http://127.0.0.1 (albo przez https).",
        "Otwórz adres, który wypisał skrypt ./uruchom-przegladarka.sh, albo użyj tunelu SSH opisanego w README.",
      ],
    });
    return;
  }
  setState("kamera");
  showMessage({
    title: "Uruchamiam kamerę",
    text: ["Gdy przeglądarka zapyta o dostęp do kamery, wybierz „Zezwalaj”."],
  });
  try {
    await startCamera();
  } catch (err) {
    console.error(err);
    setState(err?.name === "NotAllowedError" || err?.name === "SecurityError" ? "blad-zgoda" : "blad-kamera");
    showMessage(cameraErrorMessage(err));
    return;
  }
  cameraReady = true;
  document.body.dataset.kamera = "jest";
  hideMessage();
  await enterMode(selected);
}

/** Wczytuje tryb (tylko za pierwszym razem) i uruchamia go, o ile nadal jest wybrany. */
async function enterMode(entry) {
  if (!entry.instance) {
    setState("model");
    hideMessage();
    showLoading(entry.loading);
    try {
      entry.pending ??= entry.load().then(async (module) => {
        // tryb (i jego odczyt na stronie) powstaje raz; po nieudanym wczytaniu ponawiane jest samo load()
        entry.mode ??= module.createMode(stage);
        await entry.mode.load();
        return entry.mode;
      });
      entry.instance = await entry.pending;
    } catch (err) {
      entry.pending = null;
      console.error(err);
      if (selected !== entry) return;
      hideLoading();
      setState(err?.state ?? "blad-biblioteka");
      // tryb może sam podać przyczynę (np. brak WebGL 2); inaczej najczęstsza: brak pobranych plików
      const reason = err?.userMessage ?? {
        title: `Brak plików trybu ${entry.label}`,
        text: [
          "Uruchom stronę skryptem ./uruchom-przegladarka.sh. Przy pierwszym uruchomieniu pobiera on " +
            "potrzebne pliki i wtedy potrzebuje internetu.",
          "Szczegóły błędu są w konsoli przeglądarki (F12).",
        ],
      };
      showMessage({ ...reason, action: { label: "Spróbuj ponownie", run: () => enterMode(entry) } });
      return;
    }
  }
  // w czasie wczytywania wybrano inny tryb, znikła kamera albo ten tryb już ruszył
  if (selected !== entry || !cameraReady || active === entry.instance) return;
  hideLoading();
  hideMessage();
  active = entry.instance;
  document.body.dataset.silnik = active.engine ?? "";
  active.start();
  setState("dziala");
}

function selectMode(id) {
  const entry = MODES.find((mode) => mode.id === id);
  if (!entry || entry === selected) return;
  selected = entry;
  document.body.dataset.tryb = entry.id;
  try {
    localStorage.setItem(STORAGE_KEY, entry.id);
  } catch {
    // pamięć przeglądarki bywa wyłączona — tryb po prostu nie zostanie zapamiętany
  }
  for (const button of switcher.children) {
    button.setAttribute("aria-pressed", String(button.dataset.tryb === entry.id));
  }
  if (active) {
    active.stop();
    active = null;
  }
  clearOverlay();
  if (cameraReady) enterMode(entry);
}

function rememberedMode() {
  try {
    const id = localStorage.getItem(STORAGE_KEY);
    if (MODES.some((mode) => mode.id === id)) return id;
  } catch {
    // jak wyżej
  }
  return MODES[0].id;
}

function buildSwitcher() {
  for (const mode of MODES) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.tryb = mode.id;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-keyshortcuts", mode.key);
    const key = document.createElement("kbd");
    key.textContent = mode.key;
    const label = document.createElement("span");
    label.textContent = mode.label;
    button.append(key, label);
    button.addEventListener("click", () => selectMode(mode.id));
    switcher.append(button);
  }
  window.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
    const mode = MODES.find((candidate) => candidate.key === event.key);
    if (mode) selectMode(mode.id);
  });
}

function modeFailed(mode, err) {
  console.error(err);
  if (active !== mode) return;
  active.stop();
  active = null;
  setState("blad-tryb");
  showMessage({
    title: "Tryb przestał działać",
    text: ["Odśwież stronę (F5). Szczegóły błędu są w konsoli przeglądarki (F12)."],
  });
}

/** Pętla z przykładu: nowa klatka z kamery idzie do aktywnego trybu; ta sama klatka nie jest liczona drugi raz. */
function loop(now) {
  window.requestAnimationFrame(loop);
  const mode = active;
  if (!mode || busy || video.videoWidth === 0 || video.currentTime === lastVideoTime) return;
  if (now - lastAnalysisStart < mode.minInterval) return;
  lastVideoTime = video.currentTime;
  lastAnalysisStart = now;
  busy = true;
  new Promise((resolve) => resolve(mode.analyze(video, now)))
    .then((result) => {
      if (active === mode) mode.show(result);
    })
    .catch((err) => modeFailed(mode, err))
    .finally(() => {
      busy = false;
    });
}

buildSwitcher();
selectMode(rememberedMode());
window.requestAnimationFrame(loop);
startCameraAndMode();
