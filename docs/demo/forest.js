/* Draws a growing search tree on a canvas. Two shapes: "flat", from left to right with every step written out, and
   "round", a crown seen from above that turns slowly. The tree glides from one into the other. */

import { value } from "./mcts.js";

export const COLOURS = { right: [111, 171, 236], wrong: [240, 131, 148], gold: [236, 186, 85], grey: [150, 163, 180], ink: [255, 255, 255] };
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
export const SERIF = '"Source Serif 4", Georgia, serif';

const good = (node) => (node.outcome || node.verdict) === 1; // an answer by whether it is right, a step by its verdict

function glow(colour) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const fill = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  fill.addColorStop(0, rgba(colour, 0.85));
  fill.addColorStop(0.22, rgba(colour, 0.32));
  fill.addColorStop(1, rgba(colour, 0));
  g.fillStyle = fill;
  g.fillRect(0, 0, 64, 64);
  return c;
}

export class Forest {
  constructor(canvas) {
    this.canvas = canvas;
    this.g = canvas.getContext("2d");
    this.glows = { right: glow(COLOURS.right), wrong: glow(COLOURS.wrong), gold: glow(COLOURS.gold) };
    this.yaw = 0.4;
    this.pitch = 0.86;
    this.spin = 0.12;
    this.clear();
  }
  clear() {
    this.search = null;
    this.views = [];
    this.pulses = [];
    this.focus = new Set();
    this.kept = null;
    this.keptMix = 0;
    this.selected = null; // a step with a ring around it
    this.ringed = new Set(); // steps with a gold ring: mistakes that the judge did not see
    this.shape = "round";
    this.blend = 1;
    this.zoom = 0;
    this.centre = [0, 0];
    this.words = 0; // how visible the written steps are
    this.alpha = 1;
    this.frame = { x: 0, y: 0, w: 1, h: 1 }; // the part of the canvas to fill
    this.sizes = 1;
    [this.columns, this.rows, this.levels] = [0, 0, 0]; // how much room to leave, where that is known
  }
  resize(width, height, ratio) {
    this.width = width;
    this.height = height;
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    this.g.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  /* ---- what is there, and where it belongs */
  show(search, paths, { judged = true, quick = false, inTurn = 0 } = {}) {
    this.search = search;
    if (!this.views[0]) this.views[0] = { id: 0, p: [0, 0, 0], q: [0, 0, 0], grown: 1, judged: 0, wantJudged: 0 };
    const fresh = [];
    for (const path of paths) {
      let wait = 0;
      for (const id of path) {
        if (this.views[id]) continue;
        this.views[id] = { id, p: [0, 0, 0], q: [0, 0, 0], grown: -wait, judged: 0, wantJudged: judged ? 1 : 0, quick };
        fresh.push(this.views[id]);
        wait += inTurn;
      }
    }
    this.arrange();
    for (const view of fresh) view.p = view.q.slice(); // it grows where it belongs, the others make room
  }
  judge(ids) {
    for (const id of ids) if (this.views[id]) this.views[id].wantJudged = 1;
  }
  arrange() {
    const { nodes } = this.search;
    const seen = (id) => this.views[id] && nodes[id].children.filter((i) => this.views[i]);
    let leaves = 0;
    const row = {};
    const walk = (id) => {
      const children = seen(id);
      if (!children.length) return (row[id] = leaves++);
      const rows = children.map(walk);
      return (row[id] = this.shape === "flat" && rows.length % 2 ? rows[(rows.length - 1) / 2] : (rows[0] + rows.at(-1)) / 2);
    };
    walk(0);
    let depth = 1;
    for (const view of this.views) if (view) depth = Math.max(depth, nodes[view.id].depth);
    this.leaves = leaves;
    this.depth = depth;
    for (const view of this.views) {
      if (!view) continue;
      const node = nodes[view.id];
      if (this.shape === "flat") {
        const top = Math.max(0, (this.rows - leaves) / 2);
        view.q = [node.depth, row[view.id] + top, 0];
      } else {
        const angle = (2 * Math.PI * (row[view.id] + 0.5)) / Math.max(leaves, 3);
        const radius = Math.pow(node.depth, 0.86);
        view.angle = angle;
        view.q = [radius * Math.cos(angle), -0.42 * Math.pow(node.depth, 1.12), radius * Math.sin(angle)];
      }
    }
  }
  /* one phase of the search, as handed out by Search.run */
  play(search, { kind, paths, scores }, { quick = false } = {}) {
    for (const view of this.views) if (view) view.note = null;
    const note = (id, text, colour) => Object.assign(this.views[id], { note: text.replace(/-/g, "−"), noteColour: colour });
    if (kind === "expand") this.show(search, paths, { quick });
    if (kind === "solve") this.show(search, paths, { quick, inTurn: quick ? 0.16 : 0.7 });
    if (kind === "select" || kind === "backup") {
      this.focus = new Set(paths.flat());
      for (const path of paths) this.pulse(path, kind === "backup", quick ? 24 : 7);
    }
    if (kind === "select") {
      for (const { chosen, level } of scores) {
        for (const { id, value, curiosity } of level) note(id, `${value.toFixed(2)} + ${curiosity.toFixed(2)}`, id === chosen ? COLOURS.gold : COLOURS.grey);
      }
    }
    if (kind === "expand") for (const [id] of paths) note(id, search.nodes[id].report, this.colour({ id, judged: 1 }));
    if (kind === "backup") {
      for (const path of paths) this.views[path.at(-1)].told = 1;
      for (const id of paths.flat()) note(id, `value ${value(search.nodes[id]).toFixed(2)}`, COLOURS.gold);
    }
  }
  setShape(shape) {
    this.shape = shape;
    if (this.search) this.arrange();
  }

  /* gold light that runs along a path: down when a step is selected, up when a result is written back */
  pulse(ids, up = false, speed = 7) {
    this.pulses.push({ ids: up ? ids.slice().reverse() : ids.slice(), up, at: 0, speed });
  }

  /* ---- time */
  advance(dt) {
    const near = (rate) => 1 - Math.exp(-rate * dt);
    this.yaw += this.spin * dt;
    this.blend += ((this.shape === "round" ? 1 : 0) - this.blend) * near(3.2);
    this.keptMix += ((this.kept ? 1 : 0) - this.keptMix) * near(4);
    for (const view of this.views) {
      if (!view) continue;
      for (let i = 0; i < 3; i++) view.p[i] += (view.q[i] - view.p[i]) * near(view.quick ? 9 : 6);
      view.grown = Math.min(1, view.grown + dt * (view.quick ? 5 : 2.6));
      if (view.grown >= 1) view.judged += (view.wantJudged - view.judged) * near(7);
    }
    for (const pulse of this.pulses) pulse.at += dt * pulse.speed;
    this.pulses = this.pulses.filter((pulse) => pulse.at < pulse.ids.length + 0.6);

    // the camera keeps the whole crown, or the whole table of steps, inside the frame
    const f = this.frame;
    const w = f.w * this.width;
    const h = f.h * this.height;
    const reach = Math.pow(this.levels || this.depth || 1, 0.86);
    const round = Math.min(w / (2.25 * reach), h / (1.78 * reach));
    const flat = w / ((this.columns || this.depth || 1) + 0.62);
    this.rowHeight = Math.min(h / Math.max(this.rows, this.leaves, 3), 78 * this.sizes);
    const want = this.shape === "round" ? round : flat;
    this.zoom = this.zoom ? this.zoom + (want - this.zoom) * near(3) : want;
  }

  place([x, y, z]) {
    const f = this.frame;
    const middle = [(f.x + f.w / 2) * this.width, (f.y + f.h / 2) * this.height];
    // round: turn, tilt, a little perspective
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const a = x * cy - z * sy, b = x * sy + z * cy;
    const lift = y + 0.2 * Math.pow(this.levels || this.depth || 1, 1.12);
    const v = lift * cp + b * sp, far = -lift * sp + b * cp;
    const nearness = 1 / (1 - 0.055 * far * Math.min(1, 8 / (this.depth || 1)));
    const round = [middle[0] + a * this.zoom * nearness, middle[1] + v * this.zoom * nearness, nearness];
    if (this.blend > 0.999) return round;
    const top = f.y * this.height + (f.h * this.height - this.rowHeight * Math.max(this.rows, this.leaves)) / 2;
    const flat = [f.x * this.width + (x + 0.06) * this.zoom, top + (y + 0.5) * this.rowHeight, 1];
    const t = this.blend;
    return flat.map((p, i) => p + (round[i] - p) * t);
  }

  /* ---- drawing */
  colour(view) {
    const node = this.search.nodes[view.id];
    const goal = good(node) ? COLOURS.right : COLOURS.wrong;
    return mix(COLOURS.grey, goal, ease(view.judged));
  }
  presence(view) {
    if (!this.keptMix) return 1;
    return 1 - this.keptMix * (this.kept && this.kept.has(view.id) ? 0 : 0.86);
  }
  curve(a, b) {
    // both shapes leave the parent along the way it was going and arrive level (flat) or outwards (round)
    if (this.blend < 0.5) {
      const reach = Math.min(0.3 * this.zoom, 60);
      return [a[0] + reach * 0.62, a[1], a[0] + reach * 0.38, b[1], a[0] + reach, b[1]];
    }
    return null;
  }
  trace(g, view, share = 1) {
    const node = this.search.nodes[view.id];
    const parent = this.views[node.parent];
    const a = this.place(parent.p), b = this.place(view.p);
    if (share <= 0) {
      g.beginPath(); // nothing to stroke yet
      return a;
    }
    if (this.blend < 0.5) {
      const c = this.curve(a, b);
      const x = a[0] + (b[0] - a[0]) * share;
      g.beginPath();
      g.moveTo(a[0], a[1]);
      if (x > c[4]) {
        g.bezierCurveTo(...c);
        g.lineTo(x, b[1]);
      } else {
        const t = (x - a[0]) / (c[4] - a[0]);
        g.lineTo(x, a[1] + (b[1] - a[1]) * ease(t));
      }
      return [x, x > c[4] ? b[1] : a[1] + (b[1] - a[1]) * ease((x - a[0]) / (c[4] - a[0]))];
    }
    const m = [(parent.p[0] * 0.45 + view.p[0] * 0.55), (parent.p[1] + view.p[1]) / 2, parent.p[2] * 0.45 + view.p[2] * 0.55];
    const pr = Math.hypot(parent.p[0], parent.p[2]);
    const grow = pr > 0.01 ? (pr + 0.5) / pr : 0;
    const k = this.place(pr > 0.01 ? [parent.p[0] * grow, m[1], parent.p[2] * grow] : m);
    g.beginPath();
    g.moveTo(a[0], a[1]);
    if (share >= 1) {
      g.quadraticCurveTo(k[0], k[1], b[0], b[1]);
      return [b[0], b[1]];
    }
    const at = (t) => [0, 1].map((i) => (1 - t) ** 2 * a[i] + 2 * t * (1 - t) * k[i] + t * t * b[i]);
    for (let t = 0.1; t < share; t += 0.1) g.lineTo(...at(t));
    g.lineTo(...at(share));
    return at(share);
  }
  draw() {
    const { g } = this;
    if (!this.search) return;
    g.save();
    g.lineCap = g.lineJoin = "round";
    const views = this.views.filter((view) => view && view.id);
    const thin = this.blend > 0.5;
    const crowd = thin ? Math.max(0.42, Math.min(1, 9 / Math.sqrt(views.length + 20))) : 1;
    const size = this.sizes;
    // light
    g.globalCompositeOperation = "lighter";
    for (const view of views) {
      const there = this.presence(view) * this.alpha;
      if (there < 0.3) continue;
      const c = this.colour(view);
      this.trace(g, view, ease(view.grown));
      g.strokeStyle = rgba(c, 0.1 * there * (0.25 + view.judged));
      g.lineWidth = (thin ? 8 * crowd : 10) * size;
      g.stroke();
    }
    for (const view of views) {
      if (view.grown < 1) continue;
      const there = this.presence(view) * this.alpha;
      const node = this.search.nodes[view.id];
      const [x, y, s] = this.place(view.p);
      const r = (thin ? 17 * crowd * s : 21) * size * (0.4 + 0.6 * view.judged) * (node.outcome ? 1.5 : 1);
      g.globalAlpha = 0.75 * there * view.judged;
      g.drawImage(this.glows[good(node) ? "right" : "wrong"], x - r, y - r, 2 * r, 2 * r);
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
    // the selected path
    for (const view of views) {
      if (!this.focus.has(view.id)) continue;
      this.trace(g, view);
      g.strokeStyle = rgba(COLOURS.gold, 0.34 * this.alpha);
      g.lineWidth = (thin ? 7 : 11) * size;
      g.stroke();
    }
    // steps
    for (const view of views) {
      const there = this.presence(view) * this.alpha;
      const node = this.search.nodes[view.id];
      this.trace(g, view, ease(view.grown));
      g.strokeStyle = rgba(this.colour(view), (thin ? 0.35 + 0.5 * view.judged : 0.6 + 0.35 * view.judged) * there);
      g.lineWidth = (thin ? (0.9 + 0.55 * Math.log2(node.visits + 1)) * Math.max(0.6, crowd) : 2.4) * size;
      g.stroke();
    }
    for (const view of views) {
      if (view.grown < 1) continue;
      const there = this.presence(view) * this.alpha;
      const node = this.search.nodes[view.id];
      const [x, y, s] = this.place(view.p);
      if (thin) {
        const r = (node.outcome ? 3.6 : 2.4) * Math.max(0.55, crowd) * s * size;
        g.beginPath();
        g.arc(x, y, r, 0, 7);
        g.fillStyle = rgba(mix(this.colour(view), COLOURS.ink, 0.45), there);
        g.fill();
        if (this.ringed.has(view.id)) this.ring(x, y, 6.5 * s * size, COLOURS.gold);
      } else this.mark(x, y, node, view, there);
      if (view.id === this.selected) this.ring(x, y, 15 * size, COLOURS.ink);
    }
    const [x, y] = this.place(this.views[0].p);
    g.beginPath();
    g.arc(x, y, (thin ? 5 : 7) * size, 0, 7);
    g.fillStyle = rgba(COLOURS.ink, 0.95 * this.alpha);
    g.fill();
    if (this.words > 0.01 && this.blend < 0.4) this.write(views);
    this.drawPulses();
    g.restore();
  }
  ring(x, y, r, colour) {
    const { g } = this;
    g.beginPath();
    g.arc(x, y, r, 0, 7);
    g.strokeStyle = rgba(colour, this.alpha);
    g.lineWidth = 1.8 * this.sizes;
    g.stroke();
  }
  mark(x, y, node, view, there) {
    const { g } = this;
    const r = 9.5 * this.sizes;
    const t = ease(view.judged);
    g.beginPath();
    g.arc(x, y, r, 0, 7);
    g.fillStyle = "#121c28";
    g.fill();
    g.strokeStyle = rgba(COLOURS.grey, (1 - t) * there);
    g.lineWidth = 1.8 * this.sizes;
    g.stroke();
    if (t < 0.05) return;
    g.fillStyle = rgba(this.colour(view), t * there);
    g.fill();
    g.strokeStyle = `rgba(14,20,28,${t * there})`;
    g.lineWidth = 2.3 * this.sizes;
    g.beginPath();
    const u = r * 0.4;
    if (good(node)) {
      g.moveTo(x - u * 1.05, y + u * 0.05);
      g.lineTo(x - u * 0.25, y + u * 0.85);
      g.lineTo(x + u * 1.15, y - u * 0.8);
    } else {
      g.moveTo(x - u * 0.85, y - u * 0.85);
      g.lineTo(x + u * 0.85, y + u * 0.85);
      g.moveTo(x + u * 0.85, y - u * 0.85);
      g.lineTo(x - u * 0.85, y + u * 0.85);
    }
    g.stroke();
  }
  /* as much of a text as there is room for */
  fitting(text, room) {
    if (this.g.measureText(text).width <= room) return text;
    let end = text.length - 1;
    while (end > 1 && this.g.measureText(`${text.slice(0, end).trimEnd()}…`).width > room) end -= 1;
    return `${text.slice(0, end).trimEnd()}…`;
  }
  write(views) {
    const { g } = this;
    const k = this.sizes;
    g.textBaseline = "alphabetic";
    for (const view of views) {
      if (view.grown < 0.98) continue;
      const node = this.search.nodes[view.id];
      const there = this.presence(view) * this.alpha * this.words;
      const [x, y] = this.place(view.p);
      const [px, py] = this.place(this.views[node.parent].p);
      const middle = (px + (Math.abs(py - y) < 2 ? 0 : Math.min(0.3 * this.zoom, 60)) + x) / 2;
      g.textAlign = "center";
      g.font = `400 ${17 * k}px ${SERIF}`;
      g.fillStyle = rgba(COLOURS.ink, 0.92 * there);
      g.fillText(this.fitting(node.text, Math.min(this.zoom - 6 * k, 2 * (x - middle) + 14 * k)), middle, y - 12.5 * k);
      if (view.note) {
        g.font = `400 ${15.5 * k}px ${SERIF}`;
        g.fillStyle = rgba(view.noteColour || COLOURS.grey, there);
        g.fillText(view.note, middle, y + 20 * k);
      }
      if (node.outcome && view.told) {
        g.textAlign = "left";
        g.font = `600 ${19 * k}px ${SERIF}`;
        g.fillStyle = rgba(node.outcome === 1 ? COLOURS.right : COLOURS.wrong, there * Math.min(1, view.told));
        g.fillText(node.outcome === 1 ? "right" : "wrong", x + 17 * k, y + 6 * k);
      }
    }
  }
  drawPulses() {
    const { g } = this;
    g.globalCompositeOperation = "lighter";
    for (const pulse of this.pulses) {
      for (let tail = 0; tail < 9; tail++) {
        const at = pulse.at - tail * 0.075;
        const leg = Math.floor(at);
        if (at < 0 || leg >= pulse.ids.length) continue;
        const view = this.views[pulse.ids[leg]];
        if (!view) continue;
        const [x, y] = this.trace(g, view, pulse.up ? 1 - (at - leg) : at - leg);
        const r = (this.blend > 0.5 ? 13 : 17) * this.sizes * (1 - tail / 10);
        g.globalAlpha = (this.blend > 0.5 ? 0.5 : 0.85) * (1 - tail / 9) * this.alpha;
        g.drawImage(this.glows.gold, x - r, y - r, 2 * r, 2 * r);
      }
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
  }

  /* the step under the pointer */
  at(x, y, reach = 16) {
    let best = null, least = reach * reach;
    for (const view of this.views) {
      if (!view || !view.id || view.grown < 1) continue;
      const [px, py] = this.place(view.p);
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < least) [best, least] = [view.id, d];
    }
    return best;
  }
}
