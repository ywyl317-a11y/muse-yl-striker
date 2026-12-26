// Original Armor controller for battle.training (Season 3 first, Season 2 compatible).
//
// Idea: a two-MBT fist fights for the heaviest objective under scout spotting,
// while the scouts bank/contest the flank points and cover anti-air duty. MBTs halt before their gun is ready (no moving
// dispersion in s3), keep a range band that outranges light guns, focus one target,
// lead moving targets, check the firing lane for friendlies (s3 friendly fire) and
// for terrain that would eat the shell, and zig-zag on a front-armor diagonal while
// reloading. Navigation follows Dijkstra distance fields precomputed in hello()
// (one per objective plus own spawn), so buildings/rivers/ruins are routed around
// by gradient descent instead of bumping into them.

const FP = 65536;
const FULL = 4096;
const DRAFT = ["mbt", "mbt", "scout", "scout"];

let R = null;          // rules
let MAP = null;
let SIDE = 0;
let FIELDS = [];       // distance field per objective (tiles, weighted)
let SPAWN_FIELD = null;
let SPAWN = [0, 0];    // own spawn, tiles
let ESPAWN = [0, 0];   // enemy spawn, tiles
let CENTRE = 0;        // index of the heaviest / central objective
let memory = new Map(); // enemy id -> last seen estimate
let unitState = new Map(); // own id -> {reverseUntil, zigFlip, lastX,lastY,lastTick, stuckSide}
let tickNow = 0;
let mainEnemySince = -1;

// ---------- small helpers (positions in tiles unless noted) ----------
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const dist = (ax, ay, bx, by) => Math.hypot(bx - ax, by - ay);
function angTo(ax, ay, bx, by) {
  return Math.round(Math.atan2(by - ay, bx - ax) / (2 * Math.PI) * FULL) & (FULL - 1);
}
function angDiff(a, b) { let d = (b - a) & (FULL - 1); return d > FULL / 2 ? d - FULL : d; }
const rad = a => a / FULL * 2 * Math.PI;
function tileAt(x, y) {
  const tx = Math.floor(x), ty = Math.floor(y);
  if (tx < 0 || ty < 0 || tx >= MAP.width || ty >= MAP.height) return -1;
  return ty * MAP.width + tx;
}
function passable(x, y) {
  const i = tileAt(x, y);
  return i >= 0 && (R.terrainSpeed[MAP.terrain[i]] ?? 0) > 0;
}
function heightAt(x, y) {
  const i = tileAt(x, y);
  return i >= 0 ? MAP.heights[i] : 0;
}

// Dijkstra over passable tiles; entering a tile costs 1/speedFactor so roads are
// preferred and forest/fords are priced in. Returns Float32Array of tile costs.
function distanceField(gx, gy) {
  const W = MAP.width, H = MAP.height, N = W * H;
  // integer costs (x60): plain 60, forest 120, ford 100, road 38 -- Dial's
  // bucket queue, no heap, fast enough to run several fields inside hello()
  const field = new Int32Array(N).fill(0x3fffffff);
  let start = -1;
  outer: for (let r = 0; r < 12; r++) {
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
      const x = Math.floor(gx) + dx, y = Math.floor(gy) + dy;
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      const i = y * W + x;
      if ((R.terrainSpeed[MAP.terrain[i]] ?? 0) > 0) { start = i; break outer; }
    }
  }
  if (start < 0) return field;
  const costTable = [];
  for (let cls = 0; cls < 16; cls++) {
    const sp = R.terrainSpeed[cls] ?? 0;
    costTable[cls] = sp > 0 ? Math.max(1, Math.round(60 * FP / sp)) : 0;
  }
  const buckets = Array.from({ length: 1024 }, () => []);
  field[start] = 0;
  buckets[0].push(start);
  let cur = 0, remaining = 1;
  while (remaining > 0) {
    const bucket = buckets[cur & 1023];
    if (!bucket.length) { cur++; continue; }
    const i = bucket.pop();
    remaining--;
    if (field[i] !== cur) continue; // stale entry
    const x = i % W, y = (i / W) | 0;
    for (let d = 0; d < 4; d++) {
      const nx = x + (d === 0 ? 1 : d === 1 ? -1 : 0);
      const ny = y + (d === 2 ? 1 : d === 3 ? -1 : 0);
      if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
      const ni = ny * W + nx;
      const step = costTable[MAP.terrain[ni]] || 0;
      if (!step) continue;
      const nc = cur + step;
      if (nc < field[ni]) {
        field[ni] = nc;
        buckets[nc & 1023].push(ni);
        remaining++;
      }
    }
  }
  return field;
}

// Desired heading (angle units) that descends a distance field from (x,y).
// Samples a fan of probe points; probes that cross impassable tiles are rejected,
// which keeps hulls from cutting building corners.
function fieldHeading(field, x, y, heading) {
  const here = field[tileAt(x, y)] ?? Infinity;
  let bestA = null, bestScore = Infinity;
  for (let k = 0; k < 24; k++) {
    const a = k * (FULL / 24);
    const r = rad(a), cx = Math.cos(r), cy = Math.sin(r);
    const px = -cy, py = cx; // perpendicular, for hull clearance
    // the whole swept disc must stay on passable ground: no corner cutting
    // between buildings and no hopping a one-tile water gap with the probe
    let ok = true;
    for (const d of [0.8, 1.6]) {
      if (!passable(x + cx * d, y + cy * d) ||
          !passable(x + cx * d + px * 0.55, y + cy * d + py * 0.55) ||
          !passable(x + cx * d - px * 0.55, y + cy * d - py * 0.55)) { ok = false; break; }
    }
    if (!ok) continue;
    const v = field[tileAt(x + cx * 1.6, y + cy * 1.6)];
    if (v >= 0x3fffffff) continue;
    const score = v + Math.abs(angDiff(heading, a)) / FULL * 72;
    if (score < bestScore) { bestScore = score; bestA = a; }
  }
  if (bestA === null || bestScore > here + 110) return null; // boxed in / at goal
  return bestA;
}

// Local steering toward a point with obstacle fan (for goals without a field).
function pointHeading(x, y, gx, gy) {
  const want = angTo(x, y, gx, gy);
  for (const off of [0, 256, -256, 512, -512, 768, -768, 1024, -1024, 1400, -1400]) {
    const a = (want + off) & (FULL - 1), r = rad(a);
    if (passable(x + Math.cos(r) * 1.6, y + Math.sin(r) * 1.6) &&
        passable(x + Math.cos(r) * 3.0, y + Math.sin(r) * 3.0)) return a;
  }
  return want;
}

// Rough shell-path check: ruins/buildings and ground rising above the shot line
// stop direct shells; four forest tiles stop one too. Sampling every half tile
// is cheap and good enough to avoid wasting a 4 s reload into a hillside.
function shotClear(x1, y1, x2, y2) {
  const d = dist(x1, y1, x2, y2);
  if (d < 1.5) return true;
  const h1 = heightAt(x1, y1) + 5, h2 = heightAt(x2, y2) + 3;
  let forest = 0, lastForest = -1;
  const steps = Math.ceil(d * 2);
  for (let s = 1; s < steps; s++) {
    const t = s / steps;
    const x = x1 + (x2 - x1) * t, y = y1 + (y2 - y1) * t;
    const i = tileAt(x, y);
    if (i < 0) return false;
    const cls = MAP.terrain[i];
    if (cls === 6 || cls === 8) return false;
    if (cls === 1 && i !== lastForest) { lastForest = i; if (++forest >= 4) return false; }
    if (MAP.heights[i] > h1 + (h2 - h1) * t + 2) return false;
  }
  return true;
}

// Is a friendly ground hull sitting in the firing lane? (s3 friendly fire)
function laneBlocked(u, tx, ty, friends) {
  const dx = tx - u.x, dy = ty - u.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1) return false;
  for (const f of friends) {
    if (f.id === u.id || !f.alive || f.kind === "drone") continue;
    const t = ((f.x - u.x) * dx + (f.y - u.y) * dy) / len2;
    if (t < 0.04 || t > 0.96) continue;
    const px = u.x + dx * t, py = u.y + dy * t;
    if (dist(f.x, f.y, px, py) < 1.25) return true;
  }
  return false;
}

// Expected direct-hit damage after armor facing (front +-60 deg, then side, rear).
function expectedDamage(shooter, target, gunDamage) {
  const spec = R.units[target.kind];
  if (!spec) return gunDamage;
  if (target.kind === "drone") return gunDamage * 2;
  const bearing = angTo(target.x, target.y, shooter.x, shooter.y);
  const off = Math.abs(angDiff(target.heading, bearing));
  const armor = off <= 683 ? spec.armor[0] : off >= FULL / 2 - 683 ? spec.armor[2] : spec.armor[1];
  return Math.max(1, gunDamage - armor);
}

const THREAT = { mbt: 100, missile: 85, artillery: 70, apc: 45, scout: 35, engineer: 30, drone: 12 };

function predicted(c, ticksAhead) {
  const r = rad(c.heading);
  const v = c.speed / FP; // tiles per tick
  return [c.x + Math.cos(r) * v * ticksAhead, c.y + Math.sin(r) * v * ticksAhead];
}

globalThis.controller = {
  draft(h) {
    const d = h && h.draft;
    if (!d) return undefined;
    const cost = DRAFT.reduce((s, k) => s + (d.costs[k] ?? 99), 0);
    if (cost <= d.budget && DRAFT.length >= d.min && DRAFT.length <= d.max &&
        DRAFT.every(k => d.roster.includes(k))) return DRAFT.slice();
    return undefined;
  },

  hello(h) {
    R = h.rules; MAP = h.map; SIDE = h.side;
    memory = new Map(); unitState = new Map(); tickNow = 0; mainEnemySince = -1;
    const sp = MAP.spawns || [[16, 64], [111, 64]];
    SPAWN = sp[SIDE].slice();
    ESPAWN = sp[1 - SIDE].slice();
    FIELDS = (h.objectives || []).map(o => distanceField(o.x / FP, o.y / FP));
    SPAWN_FIELD = distanceField(SPAWN[0] + 0.5, SPAWN[1] + 0.5);
    // main objective: heaviest, tie-broken toward map centre
    CENTRE = 0;
    let best = -1;
    (h.objectives || []).forEach((o, i) => {
      const dc = dist(o.x / FP, o.y / FP, MAP.width / 2, MAP.height / 2);
      const s = o.weight * 100 - dc;
      if (s > best) { best = s; CENTRE = i; }
    });
  },

  tick(o) {
    tickNow = o.tick;
    const mine = o.units.filter(u => u.alive).map(u => ({
      ...u, x: u.x / FP, y: u.y / FP, speedT: Math.abs(u.speed) / FP,
    }));
    const byId = new Map(mine.map(u => [u.id, u]));
    // refresh contact memory (positions in tiles, speed kept in FP/tick)
    const seenNow = new Set();
    for (const c of o.contacts) {
      seenNow.add(c.id);
      memory.set(c.id, {
        id: c.id, kind: c.kind, x: c.x / FP, y: c.y / FP, heading: c.heading,
        speed: c.speed, hpFrac: c.hpFrac / FP, lastSeen: o.tick, seenBy: c.seenBy || [],
      });
    }
    for (const [id, m] of memory) {
      if (o.tick - m.lastSeen > 600) memory.delete(id);
    }
    const contacts = [...memory.values()].filter(m => o.tick - m.lastSeen <= 60)
      .map(m => {
        if (seenNow.has(m.id)) return m;
        const [px, py] = predicted(m, o.tick - m.lastSeen);
        return { ...m, x: px, y: py, stale: true };
      });
    const live = contacts.filter(c => seenNow.has(c.id));

    const objectives = (o.objectives || []).map((ob, i) => ({
      ...ob, x: ob.x / FP, y: ob.y / FP, radius: ob.radius / FP, index: i,
    }));
    const main = objectives[CENTRE] || { x: MAP.width / 2, y: MAP.height / 2, radius: 6, weight: 1, index: -1 };
    const centreOpens = (R.objectives && R.objectives.centreOpensAt) || 0;
    const scoreDiff = o.score[SIDE] - o.score[1 - SIDE];
    const ticksLeft = R.maxTicks - o.tick;

    // ---- squad-level target: focus fire on the most valuable killable ground target
    const mbts = mine.filter(u => u.kind === "mbt");
    const fist = mbts.length ? mbts : mine.filter(u => u.kind !== "drone");
    const fistC = fist.length
      ? [fist.reduce((s, u) => s + u.x, 0) / fist.length,
         fist.reduce((s, u) => s + u.y, 0) / fist.length]
      : [SPAWN[0], SPAWN[1]];
    let primary = null, primaryScore = -1;
    for (const c of live) {
      if (c.kind === "drone") continue; // MBT cannon cannot hit it in s3
      const d = dist(fistC[0], fistC[1], c.x, c.y);
      if (d > 46) continue;
      const s = (THREAT[c.kind] || 30) * (1.6 - c.hpFrac) - d * 0.7 +
                (dist(c.x, c.y, main.x, main.y) < main.radius + 4 ? 25 : 0);
      if (s > primaryScore) { primaryScore = s; primary = c; }
    }
    if (main.owner !== null && main.owner !== SIDE) { if (mainEnemySince < 0) mainEnemySince = o.tick; }
    else mainEnemySince = -1;
    const enemyNearMain = live.some(c => c.kind !== "drone" &&
      dist(c.x, c.y, main.x, main.y) < main.radius + 10);
    const mainContested = main.state === "contested" || enemyNearMain;

    // flank assignment for capture-capable light units: best non-main objective
    // by weight over distance from our spawn (usually our-side flank).
    const flanks = objectives.filter(ob => ob.index !== CENTRE)
      .sort((a, b) => (b.weight / (8 + dist(SPAWN[0], SPAWN[1], b.x, b.y))) -
                      (a.weight / (8 + dist(SPAWN[0], SPAWN[1], a.x, a.y))));

    const orders = [];
    let scoutIdx = 0, mbtIdx = 0;
    for (const u of mine) {
      const spec = R.units[u.kind];
      const order = { id: u.id };
      let st = unitState.get(u.id);
      if (!st) { st = { reverseUntil: 0, reverseCd: 0, blockedTicks: 0, zig: (u.id % 2 ? 1 : -1), zigUntil: 0, px: u.x, py: u.y, pt: o.tick }; unitState.set(u.id, st); }

      // ---------- decide a movement goal ----------
      let goal = null;       // [x,y] tiles
      let field = null;      // distance field to descend
      let arriveR = 1.2;     // stop radius around goal
      let wantSpeed = 1;     // throttle fraction cap
      let holdHeading = null; // hull heading to keep while stationary
      const hpFrac = u.hp / u.maxHp;

      // artillery dodge overrides everything else
      let dodge = null;
      for (const inc of o.incoming || []) {
        const ix = inc.x / FP, iy = inc.y / FP;
        if (dist(u.x, u.y, ix, iy) < 4.6 && inc.ticks <= 25) { dodge = [ix, iy, inc.ticks]; break; }
      }

      const myTarget = pickTarget(u, live, primary);
      const targetDist = myTarget ? dist(u.x, u.y, myTarget.x, myTarget.y) : Infinity;

      if (u.kind === "drone") {
        // spotter: hover ahead of the fist toward the main objective / last contact,
        // staying outside light AA range of known enemies.
        let ax = main.x, ay = main.y;
        if (primary) { ax = primary.x; ay = primary.y; }
        else if (contacts.length) { ax = contacts[0].x; ay = contacts[0].y; }
        const dir = Math.atan2(ay - fistC[1], ax - fistC[0]);
        const orbit = o.tick / 90 + u.id;
        goal = [fistC[0] + Math.cos(dir) * 3 - Math.sin(dir) * 6 + Math.cos(orbit) * 2.5,
                fistC[1] + Math.sin(dir) * 3 + Math.cos(dir) * 6 + Math.sin(orbit) * 2.5];
        // keep clear of anti-air contacts (scout/apc/engineer/artillery MG, missile)
        for (const c of live) {
          const aaRange = c.kind === "missile" ? 34 : c.kind === "scout" ? 21 :
                          c.kind === "apc" ? 17 : (c.kind === "engineer" || c.kind === "artillery") ? 11 : 0;
          if (!aaRange) continue;
          const d = dist(u.x, u.y, c.x, c.y);
          if (d < aaRange) {
            const away = Math.atan2(u.y - c.y, u.x - c.x);
            goal = [c.x + Math.cos(away) * (aaRange + 3), c.y + Math.sin(away) * (aaRange + 3)];
          }
        }
        goal[0] = clamp(goal[0], 2, MAP.width - 2);
        goal[1] = clamp(goal[1], 2, MAP.height - 2);
        arriveR = 0.8;
      } else if (u.kind === "scout" || (u.kind === "apc" && scoutIdx === 0 && !mbts.length)) {
        const myFlank = flanks[Math.min(scoutIdx, Math.max(0, flanks.length - 1))];
        scoutIdx++;
        const flankHeld = myFlank && myFlank.owner === SIDE && myFlank.state === "held";
        const flankThreat = myFlank && live.some(c => c.kind !== "drone" &&
          dist(c.x, c.y, myFlank.x, myFlank.y) < myFlank.radius + 9);
        if (myTarget && myTarget.kind === "drone" && targetDist < 24) {
          goal = ringPoint(u, myTarget, 14); // chase the drone down
        } else if (hpFrac < 0.35 && myTarget && targetDist < 26) {
          goal = [fistC[0], fistC[1]]; field = null; // fall back to the fist
        } else if (myFlank && !live.some(c => c.kind === "drone" &&
                     dist(c.x, c.y, fistC[0], fistC[1]) < 26)) {
          // bank the flank and stay on it; only an enemy drone near the fist
          // pulls the scout away for anti-air duty
          goal = [myFlank.x, myFlank.y]; field = FIELDS[myFlank.index]; arriveR = myFlank.radius * 0.45;
          // if a stronger enemy is sitting on it, hover at the edge instead of feeding
          const strong = live.some(c => (c.kind === "mbt" || c.kind === "apc") &&
            dist(c.x, c.y, myFlank.x, myFlank.y) < myFlank.radius + 3);
          if (strong && !mbts.length) { goal = ringPoint(u, myFlank, myFlank.radius + 7); field = null; }
          if (strong && mbts.length && dist(fistC[0], fistC[1], myFlank.x, myFlank.y) > 34) {
            goal = ringPoint(u, myFlank, myFlank.radius + 6); field = null;
          }
        } else {
          // flank banked and quiet: screen the fist / contest centre edge
          goal = [main.x + (u.x < main.x ? -1 : 1) * main.radius * 0.5, main.y];
          field = FIELDS[CENTRE]; arriveR = 2.5;
        }
        // combat spacing for the scout gun (not while banking a flank point)
        const banking = myFlank && dist(u.x, u.y, myFlank.x, myFlank.y) < myFlank.radius + 3;
        if (!banking && myTarget && myTarget.kind !== "drone" && targetDist < 26 &&
            expectedDamage(u, myTarget, spec.gun.damage) >= 4) {
          goal = ringPoint(u, myTarget, 15.5); field = null;
        } else if (!banking && myTarget && myTarget.kind === "mbt" && targetDist < 24 &&
                   expectedDamage(u, myTarget, spec.gun.damage) < 4) {
          // cannot hurt an MBT from this facing: swing wide for a rear shot or keep away
          const behind = rad(myTarget.heading) + Math.PI;
          goal = [myTarget.x + Math.cos(behind) * 13, myTarget.y + Math.sin(behind) * 13];
          field = null;
          if (targetDist < 15) goal = ringPoint(u, myTarget, 19);
        }
      } else if (u.kind === "artillery" || u.kind === "missile") {
        // standoff shooter: trail the fist, keep inside weapon envelope
        const back = Math.atan2(SPAWN[1] - main.y, SPAWN[0] - main.x);
        goal = [fistC[0] + Math.cos(back) * 12, fistC[1] + Math.sin(back) * 12];
        if (myTarget && targetDist < (spec.gun.minRange / FP) + 4) goal = ringPoint(u, myTarget, (spec.gun.minRange / FP) + 9);
        arriveR = 2;
        if (u.ammo === 0) { goal = [SPAWN[0] + 0.5, SPAWN[1] + 0.5]; field = SPAWN_FIELD; arriveR = 1.5; }
      } else {
        // MBT / APC / engineer: the fist. Fight around the main objective.
        const slot = mbtIdx++;
        const sideSign = slot % 2 === 0 ? -1 : 1;
        const toEnemy = Math.atan2(ESPAWN[1] - main.y, ESPAWN[0] - main.x);
        const perp = toEnemy + Math.PI / 2;
        // assigned spot inside the objective, spread laterally, own-side biased
        let spot = [main.x + Math.cos(perp) * sideSign * 3.2 - Math.cos(toEnemy) * 1.5,
                    main.y + Math.sin(perp) * sideSign * 3.2 - Math.sin(toEnemy) * 1.5];
        if (!passable(spot[0], spot[1])) spot = [main.x, main.y];

        const lowAmmo = u.ammo >= 0 && u.ammo <= 2;
        const partnerHasAmmo = mbts.some(m => m.id !== u.id && (m.ammo < 0 || m.ammo > 5));
        if (lowAmmo && partnerHasAmmo && !mainContested && o.tick > 900) {
          goal = [SPAWN[0] + 0.5, SPAWN[1] + 0.5]; field = SPAWN_FIELD; arriveR = 1.6;
        } else if (primary && targetDist < 52) {
          // combat positioning: range band + front-armor zig-zag while reloading,
          // dead stop shortly before the gun is ready -- but only with a clear shot.
          // If the enemy is banking the main point and we cannot hurt them from
          // here, drive onto the point and contest it instead of plinking.
          const ideal = primary.kind === "mbt" ? 21 : primary.kind === "missile" ? 26 : 24;
          const aggressive = scoreDiff < -1500 || (main.owner !== null && main.owner !== SIDE && ticksLeft < 1800);
          const band = aggressive ? ideal - 5 : ideal;
          const shootable = targetDist <= spec.gun.maxRange / FP * 0.99 &&
            shotClear(u.x, u.y, primary.x, primary.y) && !laneBlocked(u, primary.x, primary.y, mine);
          const mustPush = main.owner !== SIDE && dist(u.x, u.y, main.x, main.y) > main.radius * 0.8 &&
            (!shootable || (mainEnemySince > 0 && o.tick - mainEnemySince > 500 && targetDist > band));
          if (mustPush && !(shootable && u.reload === 0)) {
            goal = spot; field = FIELDS[CENTRE]; arriveR = 1.1;
            holdHeading = angTo(u.x, u.y, primary.x, primary.y);
          } else if (shootable && u.reload <= 14 && targetDist > 6) {
            goal = null; // halt and shoot
            holdHeading = angTo(u.x, u.y, primary.x, primary.y);
          } else {
            if (o.tick > st.zigUntil) { st.zig = -st.zig; st.zigUntil = o.tick + 26 + (u.id % 3) * 7; }
            const radial = Math.atan2(u.y - primary.y, u.x - primary.x);
            const rangeErr = targetDist - band;
            // move mostly tangentially on a diagonal that keeps front armor toward
            // the threat, correcting range as needed; keep lateral slot separation
            const tangent = radial + st.zig * (Math.PI / 2 - clamp(rangeErr, -8, 8) * 0.09);
            let gx = u.x + Math.cos(tangent) * 9, gy = u.y + Math.sin(tangent) * 9;
            // separation from fist partner
            for (const f of fist) {
              if (f.id === u.id) continue;
              const d = dist(u.x, u.y, f.x, f.y);
              if (d < 5.5) { gx += (u.x - f.x) / (d + 0.1) * 4; gy += (u.y - f.y) / (d + 0.1) * 4; }
            }
            goal = [gx, gy]; arriveR = 0.5;
            if (targetDist > band + 9 || !shootable) { goal = ringPoint(u, primary, Math.min(band, Math.max(12, targetDist - 7))); field = null; }
          }
        } else if (contacts.length && o.tick > centreOpens && main.owner === SIDE && scoreDiff < 0) {
          // trailing while holding centre: push the freshest contact / enemy flank
          const c = contacts[0];
          goal = [c.x, c.y]; arriveR = 16;
        } else {
          goal = spot; field = FIELDS[CENTRE]; arriveR = 1.1;
          holdHeading = angTo(u.x, u.y, ESPAWN[0], ESPAWN[1]);
        }
        if (hpFrac < 0.3 && primary && targetDist < 30 && mbts.length > 1) {
          // crippled: reverse toward spawn side while partner covers
          goal = [u.x + (SPAWN[0] - u.x) * 0.4, u.y + (SPAWN[1] - u.y) * 0.4];
          field = null; arriveR = 2;
        }
      }

      // ---------- translate goal into throttle/steer ----------
      if (dodge && u.kind !== "drone") {
        const away = Math.atan2(u.y - dodge[1], u.x - dodge[0]);
        const a = Math.round((away + (u.id % 2 ? 0.7 : -0.7)) / (2 * Math.PI) * FULL) & (FULL - 1);
        drive(order, u, spec, a, 1);
      } else if (goal && o.canMove) {
        const gd = dist(u.x, u.y, goal[0], goal[1]);
        if (gd > arriveR) {
          let a = null;
          if (field && u.kind !== "drone") a = fieldHeading(field, u.x, u.y, u.heading);
          if (a === null) a = u.kind === "drone" ? angTo(u.x, u.y, goal[0], goal[1])
                                               : pointHeading(u.x, u.y, goal[0], goal[1]);
          // stuck detection: trying to move but barely progressing
          if (o.tick - st.pt >= 50) {
            if (dist(u.x, u.y, st.px, st.py) < 0.6 && gd > arriveR + 1 && u.kind !== "drone" &&
                o.tick > st.reverseCd) {
              st.reverseUntil = o.tick + 12; st.reverseCd = o.tick + 70;
            }
            st.px = u.x; st.py = u.y; st.pt = o.tick;
          }
          st.blockedTicks = u.blocked ? st.blockedTicks + 1 : 0;
          if (st.blockedTicks > 8 && u.kind !== "drone" && o.tick > st.reverseCd) {
            st.reverseUntil = o.tick + 12; st.reverseCd = o.tick + 70; st.blockedTicks = 0;
          }
          if (o.tick < st.reverseUntil) {
            order.throttle = -FP;
            order.steer = (u.id % 2 ? 1 : -1) * FP;
          } else {
            const cap = gd < 4 ? clamp(gd / 4, 0.35, 1) : 1;
            drive(order, u, spec, a, Math.min(wantSpeed, cap));
          }
        } else {
          order.throttle = 0;
          if (holdHeading !== null && u.kind !== "drone") {
            const d = angDiff(u.heading, holdHeading);
            if (Math.abs(d) > 90) order.steer = clamp(Math.round(d / spec.turnRate * FP), -FP, FP);
          }
        }
      } else {
        order.throttle = 0;
        // halted to shoot: only correct hull facing if badly exposed (side/rear)
        if (holdHeading !== null && myTarget) {
          const d = angDiff(u.heading, holdHeading);
          if (Math.abs(d) > 700 && u.reload > 6) {
            order.steer = clamp(Math.round(d / spec.turnRate * FP), -FP, FP);
          }
        }
      }

      // ---------- weapons ----------
      armWeapon(order, u, spec, myTarget, live, mine, o);
      if (!o.canMove) { delete order.throttle; delete order.steer; }
      orders.push(order);
    }
    return { units: orders };

    function ringPoint(u, c, r) {
      const a = Math.atan2(u.y - c.y, u.x - c.x);
      return [c.x + Math.cos(a) * r, c.y + Math.sin(a) * r];
    }
    function drive(order, u, spec, wantAngle, speedFrac) {
      const d = angDiff(u.heading, wantAngle);
      order.steer = clamp(Math.round(d / spec.turnRate * FP), -FP, FP);
      // slow for sharp turns; reverse is capped at half speed in s3, so turning
      // around beats backing up except for the short unstick manoeuvre
      const ad = Math.abs(d);
      order.throttle = Math.round(FP * speedFrac * (ad > 1024 ? 0.15 : ad > 512 ? 0.45 : ad > 256 ? 0.75 : 1));
    }
    function pickTarget(u, liveContacts, primaryTarget) {
      const spec = R.units[u.kind];
      if (spec.gun.mode === "none" && !spec.secondary) return null;
      let best = null, bestScore = -1;
      for (const c of liveContacts) {
        const d = dist(u.x, u.y, c.x, c.y);
        const isDrone = c.kind === "drone";
        const gun = spec.gun.mode === "none" ? spec.secondary : spec.gun;
        const antiAir = gun.antiAir !== false; // s2: everything can hit drones
        if (isDrone && !antiAir) continue;
        if (d > (gun.maxRange / FP) * 1.45 && !(u.kind === "missile")) continue;
        if (u.kind === "missile" && d > gun.maxRange / FP + 6) continue;
        const dmg = expectedDamage(u, c, gun.damage);
        let s = dmg * (THREAT[c.kind] || 30) / (30 + (R.units[c.kind]?.hp || 60) * c.hpFrac);
        s -= Math.max(0, d - gun.maxRange / FP) * 0.08;
        if (primaryTarget && c.id === primaryTarget.id && (u.kind === "mbt" || u.kind === "apc")) s *= 2.2; // focus fire
        if (isDrone && (u.kind === "scout" || u.kind === "apc")) s *= 2.5; // AA duty
        if (s > bestScore) { bestScore = s; best = c; }
      }
      return best;
    }
    function armWeapon(order, u, spec, target, liveContacts, friends, obs) {
      if (!target) {
        // pre-aim turret toward enemy spawn / freshest memory so first contact is fast
        if (spec.gun.mode === "direct" && u.kind !== "scout") {
          const c = contacts[0];
          order.aimAt = c ? [Math.round(c.x * FP), Math.round(c.y * FP)]
                          : [Math.round(ESPAWN[0] * FP), Math.round(ESPAWN[1] * FP)];
        }
        return;
      }
      const d = dist(u.x, u.y, target.x, target.y);
      const gun = spec.gun;
      if (u.kind === "missile") {
        order.target = target.id;
        order.aimAt = [Math.round(target.x * FP), Math.round(target.y * FP)];
        if (u.reload === 0 && u.ammo !== 0 && d >= gun.minRange / FP && d <= gun.maxRange / FP &&
            (u.lockTicks || 0) >= (gun.lockTicks || 40)) order.fire = true;
        return;
      }
      if (gun.mode === "indirect") {
        // lead by shell flight time, fire only inside envelope
        const flight = 40 + d * 1; // ~2s + 0.05s/tile at 20Hz
        const [px, py] = predicted(target, flight);
        if (u.reload === 0 && u.ammo !== 0 && d >= gun.minRange / FP && d <= gun.maxRange / FP &&
            !friends.some(f => f.id !== u.id && dist(f.x, f.y, px, py) < 3.5)) {
          order.fire = [Math.round(px * FP), Math.round(py * FP)];
        } else if (spec.secondary && u.reload2 === 0 && d <= spec.secondary.maxRange / FP) {
          order.fire = true;
        }
        return;
      }
      if (gun.mode === "none") {
        // engineer MG fires along hull; only when roughly facing the target
        if (spec.secondary && u.reload2 === 0 && d <= spec.secondary.maxRange / FP &&
            Math.abs(angDiff(u.heading, angTo(u.x, u.y, target.x, target.y))) < 300) {
          order.fire = true;
        }
        if (u.kind === "engineer" && u.charges) {
          if (u.charges.smoke > 0 && u.hp / u.maxHp < 0.45 && d < 22) order.ability = "smoke";
          else if (u.charges.mine > 0 && dist(u.x, u.y, main.x, main.y) < main.radius + 2 &&
                   obs.tick > centreOpens) order.ability = "mine";
        }
        return;
      }
      // direct gun: lead the target by shell flight time
      const shellV = Math.max(0.5, gun.shellSpeed / FP); // tiles per tick
      const [px, py] = predicted(target, d / shellV);
      order.aimAt = [Math.round(px * FP), Math.round(py * FP)];
      if (u.reload !== 0 || u.ammo === 0) return;
      const pd = dist(u.x, u.y, px, py);
      if (pd > gun.maxRange / FP * 0.995) return;
      const aimErr = Math.abs(angDiff(u.turret, angTo(u.x, u.y, px, py)));
      if (aimErr > Math.max(6, gun.aimTolerance * 0.95)) return;
      // moving dispersion (s3): prefer a halted shot; allow a moving shot only
      // point-blank or when the target is about to leave range
      if (gun.moveDispersion && u.speedT > 0.03 && d > 13 && u.kind === "mbt") return;
      if (gun.moveDispersion && u.speedT > 0.09 && d > 12 && u.kind !== "mbt") return;
      if (!shotClear(u.x, u.y, px, py)) return;
      if (R.friendlyFire && laneBlocked(u, px, py, friends)) return;
      order.fire = [Math.round(px * FP), Math.round(py * FP)];
    }
  },
};
