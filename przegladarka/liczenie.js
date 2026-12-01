// Liczenie wyprostowanych palców z punktów dłoni MediaPipe Hand Landmarker (21 punktów na dłoń,
// współrzędne x, y znormalizowane do 0..1). Moduł bez zależności od przeglądarki — testy:
// node --test testy/  (z katalogu projektu).
//
// Reguła jest ta sama co w wersji w Pythonie (liczenie_palcow.py), łącznie z zamianą na piksele:
//  - cvzone (HandTrackingModule.findHands) liczy na całkowitych pikselach int(x * szerokość),
//    int(y * wysokość) — tu Math.trunc, czyli to samo co int() w Pythonie;
//  - palec wskazujący, środkowy, serdeczny i mały: reguła fingersUp z cvzone 2.0.0 — czubek
//    (punkt 8/12/16/20) wyżej na obrazie (mniejsze y) niż staw dwa punkty niżej (6/10/14/18);
//  - kciuk: poprawka z liczenie_palcow.py — czubek (4) dalej od nasady małego palca (17) niż staw
//    kciuka (3). Nie potrzebuje informacji, która to ręka, i nie zależy od odbicia lustrzanego.

export const TIP_IDS = [4, 8, 12, 16, 20];
export const MAX_HANDS = 2;

function toPixels(landmarks, width, height) {
  return landmarks.map((p) => [Math.trunc(p.x * width), Math.trunc(p.y * height)]);
}

function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/** [kciuk, wskazujący, środkowy, serdeczny, mały] — 1 = wyprostowany, 0 = zgięty. */
export function fingersUp(landmarks, width, height) {
  const lm = toPixels(landmarks, width, height);
  const thumbTip = lm[4];
  const thumbJoint = lm[3];
  const pinkyBase = lm[17];
  const fingers = [distance(thumbTip, pinkyBase) > distance(thumbJoint, pinkyBase) ? 1 : 0];
  for (let i = 1; i < 5; i++) {
    const tip = TIP_IDS[i];
    fingers.push(lm[tip][1] < lm[tip - 2][1] ? 1 : 0);
  }
  return fingers;
}

/** Suma wyprostowanych palców wszystkich dłoni (najwyżej MAX_HANDS), 0–10. Brak dłoni = 0. */
export function countFingers(hands, width, height) {
  let total = 0;
  for (const landmarks of (hands ?? []).slice(0, MAX_HANDS)) {
    total += fingersUp(landmarks, width, height).reduce((a, b) => a + b, 0);
  }
  return total;
}

/**
 * Wygładzanie wyniku, żeby liczba na ekranie nie migotała. Pamięta `size` ostatnich klatek
 * (domyślnie 5, przy 30 kl./s to ok. 1/6 s) i pokazuje wartość, która występuje wśród nich
 * najczęściej. Przy remisie zostaje dotychczasowa liczba (jeśli jest wśród remisujących),
 * a w przeciwnym razie wygrywa ta, która pojawiła się najpóźniej. Pojedyncza błędna klatka
 * nie zmienia więc wyniku, a zmiana palców pokazuje się po ok. 3 klatkach.
 */
export class CountSmoother {
  constructor(size = 5) {
    this.size = size;
    this.history = [];
    this.value = 0;
  }

  push(count) {
    this.history.push(count);
    if (this.history.length > this.size) this.history.shift();
    const votes = new Map();
    for (const c of this.history) votes.set(c, (votes.get(c) ?? 0) + 1);
    const best = Math.max(...votes.values());
    if (votes.get(this.value) !== best) {
      for (let i = this.history.length - 1; i >= 0; i--) {
        if (votes.get(this.history[i]) === best) {
          this.value = this.history[i];
          break;
        }
      }
    }
    return this.value;
  }
}
