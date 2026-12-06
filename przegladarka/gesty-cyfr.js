// Gesty na punktach MediaPipe Hand Landmarker. Odległości w pikselach klatki,
// żeby ten sam gest miał takie same proporcje w pionowym i poziomym kadrze.
const PINCH_DOWN = 0.25;
const PINCH_UP = 0.40;
const PINCH_MS = 80;
const MAX_FRAME_GAP_MS = 220;
const REACQUIRE_MS = 700;
const FINGERS = [5, 9, 13, 17];

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function jointCosine(a, joint, b) {
  const x = a.x - joint.x;
  const y = a.y - joint.y;
  const z = a.z - joint.z;
  const u = b.x - joint.x;
  const v = b.y - joint.y;
  const w = b.z - joint.z;
  return (x * u + y * v + z * w) / (Math.hypot(x, y, z) * Math.hypot(u, v, w));
}

function measureHand(landmarks, side, width, height) {
  if (landmarks?.length !== 21 || !landmarks.every((p) => Number.isFinite(p?.x) && Number.isFinite(p?.y))) {
    return null;
  }
  const points = landmarks.map(({ x, y, z }) => ({
    x: x * width, y: y * height, z: Number.isFinite(z) ? z * width : 0,
  }));
  const wrist = points[0];
  const middleBase = points[9];
  const size = distance(wrist, middleBase);
  if (size < Math.min(width, height) * 0.02) return null;
  const center = { x: (middleBase.x + wrist.x) / 2, y: (middleBase.y + wrist.y) / 2 };
  const pinch = distance(points[4], points[8]) / size;
  let straight = 0;
  let curled = 0;
  for (const i of FINGERS) {
    const [base, pip, dip, tip] = points.slice(i, i + 4);
    const bend = jointCosine(base, pip, dip);
    const reach = distance(base, tip);
    if (bend < -0.78 && jointCosine(pip, dip, tip) < -0.73 && reach > size * 0.55) straight += 1;
    // Pięść: czubek zawinięty w stronę dłoni, również przy kciuku leżącym na wskazującym.
    const inward = (wrist.x - base.x) * (tip.x - base.x) + (wrist.y - base.y) * (tip.y - base.y);
    const indexCurled = i !== 5 || (bend > -0.55 && inward > -0.12 * size * size);
    if (bend > -0.65 && reach < size * 1.10 && indexCurled) curled += 1;
  }
  const command = curled === 4 ? "clear" : straight === 4 && pinch >= PINCH_UP ? "read" : null;
  return { tip: landmarks[8], center, size, pinch, command, side };
}

function selectHand(hands, previous, now) {
  if (!previous) return hands.sort((a, b) => b.size - a.size)[0];
  const { center, size, side, time } = previous;
  const ranked = hands.map((hand) => ({
    hand,
    distance: distance(center, hand.center) / Math.max(size, hand.size),
    penalty: side && hand.side && hand.side !== side ? 0.45 : 0,
  }));
  const nearby = ranked.filter((candidate) => candidate.distance <= 1.65);
  nearby.sort((a, b) => (a.distance + a.penalty) - (b.distance + b.penalty));
  if (nearby.length === 2) {
    const [a, b] = nearby;
    if (b.distance + b.penalty - a.distance - a.penalty < 0.30) return null;
  }
  if (nearby.length) {
    const best = nearby[0];
    if (!best.penalty || best.distance < 0.45) return best.hand;
  }
  // Po dłuższej utracie można odnaleźć tę samą stronę dalej w kadrze. Pióro jest wtedy rozbrojone.
  if (now - time > REACQUIRE_MS && hands.length === 1 && side && side === hands[0].side) return hands[0];
  return null;
}

export class DigitGestures {
  constructor() {
    this.hand = null;
    this.lastSample = null;
    this.command = null;
    this.pinchSince = null;
    this.penDown = false;
    this.needsRelease = false;
  }

  interrupt() {
    if (this.penDown || this.pinchSince !== null) this.needsRelease = true;
    this.penDown = false;
    this.pinchSince = null;
    if (!this.command?.fired) this.command = null;
  }

  update(landmarks, sides, width, height, now) {
    const hands = landmarks.map((hand, i) => measureHand(hand, sides[i], width, height)).filter(Boolean);
    const hand = selectHand(hands, this.hand, now);
    const gap = this.lastSample !== null && now - this.lastSample > MAX_FRAME_GAP_MS;
    if (gap || !hand) this.interrupt();
    this.lastSample = hand ? now : null;
    if (!hand) return { tip: null, penDown: false };

    this.hand = { center: hand.center, size: hand.size, side: hand.side ?? this.hand?.side, time: now };
    if (hand.pinch >= PINCH_UP || hand.command === "read") this.needsRelease = false;
    if (hand.command) {
      this.penDown = false;
      this.pinchSince = null;
      if (this.command?.type !== hand.command) this.command = { type: hand.command, since: now, fired: false };
      const hold = hand.command === "read" ? 300 : 600;
      let action;
      if (!this.command.fired && now - this.command.since >= hold) {
        this.command.fired = true;
        action = hand.command;
      }
      return { tip: hand.tip, penDown: false, action };
    }

    this.command = null;
    if (hand.pinch >= PINCH_UP) this.penDown = false;
    if (this.needsRelease || hand.pinch >= PINCH_UP || (!this.penDown && hand.pinch > PINCH_DOWN)) {
      this.pinchSince = null;
      return { tip: hand.tip, penDown: false };
    }

    if (!this.penDown) {
      this.pinchSince ??= now;
      this.penDown = now - this.pinchSince >= PINCH_MS;
    }
    return { tip: hand.tip, penDown: this.penDown, pinchPending: !this.penDown };
  }
}
