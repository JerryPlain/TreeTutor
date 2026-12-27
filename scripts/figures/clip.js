/* The film without a sentence, for places where it is shown small: a mistake and the way around it, the search, and the
   steps it has checked turning wrong verdicts into right ones. The same toy and the same numbers as docs/demo/film.js. */
import { Film } from "/docs/demo/film.js";
import { COLOURS, SERIF } from "/docs/demo/forest.js";
import { Search, labelled, makeProblem, problemOf, random, sum } from "/docs/demo/mcts.js";

const { right: BLUE, wrong: RED, grey: GREY } = COLOURS;
const CROWN = 26;
const COLUMNS = 20;
const css = (c, a = 1) => `rgba(${c.map(Math.round)},${a})`;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
const FLIGHT = 0.16; // of the scene in which the steps fly over

export class Clip extends Film {
  restart() {
    super.restart();
    this.grid = this.flow = 0;
  }
  *script() {
    const f = this.forest;

    // ---- a wrong answer; back to a step that was right, and another way from there
    f.clear();
    const problem = problemOf([17, 25, -8]);
    Object.assign(f, { frame: { x: 0.05, y: 0.1, w: 0.95, h: 0.8 }, columns: 3, rows: 3, words: 1, shape: "flat", blend: 0, zoom: 0 });
    f.sizes = 2.7 * this.unit;
    const story = new Search(problem, {}, 1);
    const write = (parent, results) => {
      let node = parent;
      return results.map((result) => {
        const [a, b, ...rest] = node.terms;
        const step = b === undefined
          ? { text: `${a}`, terms: [a], answer: a }
          : { text: `${sum(a, b)} = ${result}`, terms: [result, ...rest], result, truth: a + b, answer: null }; // prettier-ignore
        node = story.add(node, step, "rollout");
        node.verdict = node.wrong ? -1 : 1;
        return node.id;
      });
    };
    f.show(story, []);
    yield 0.3;
    const first = write(story.root, [42, 36, 36]);
    for (const id of first) {
      f.show(story, [[id]], { judged: false });
      yield 0.3;
    }
    yield 0.15;
    f.judge([first[2]]);
    yield 1;
    f.pulse(first, true, 5);
    yield 0.5;
    f.judge([first[0]]);
    const second = write(story.nodes[first[0]], [34, 34]);
    for (const id of second) {
      f.show(story, [[id]], { judged: false });
      yield 0.3;
    }
    yield 0.1;
    f.judge([second[1]]);
    yield 0.45;
    f.judge([first[1], second[0]]);
    f.focus = new Set([first[1], second[0]]);
    yield 1.3;

    // ---- over and over
    yield* this.over(0.3, (t) => (f.alpha = 1 - t));
    f.clear();
    const whole = { x: 0, y: 0.05, w: 1, h: 0.93 };
    Object.assign(f, { frame: whole, columns: 0, rows: 0, words: 0, shape: "round", spin: 0.2, sizes: 1.15 * this.unit, levels: 10 });
    const large = new Search(makeProblem(random(CROWN), 10), { slips: 0.2, overlooks: 0.05, rounds: 60, wantRight: 999, wantWrong: 999 }, CROWN);
    f.show(large, []);
    for (const event of large.run()) {
      f.play(large, event, { quick: true });
      yield Math.max(0.05, 0.62 * 0.76 ** large.round) * { select: 0.25, expand: 0.2, solve: 0.4, backup: 0.15 }[event.kind];
    }
    f.focus = new Set();
    yield 0.6;

    // ---- what the checks agree on teaches the model: each dot is one of the 200 test solutions
    f.kept = labelled(large);
    yield 0.5;
    const aside = { x: 0.005, y: 0.1, w: 0.5, h: 0.8 };
    yield* this.over(0.9, (t) => {
      f.frame = Object.fromEntries(Object.keys(whole).map((key) => [key, whole[key] + (aside[key] - whole[key]) * ease(t)]));
      f.zoom = 0;
      this.grid = t;
    });
    yield 0.8;
    this.flights = this.plan([...f.kept].filter((id) => id));
    yield* this.over(4.2, (t) => (this.flow = t));
    yield 2.2;
    yield* this.over(0.4, (t) => (this.out = 1 - t));
  }
  /* which step flies to which dot, and when */
  plan(steps) {
    const rng = random(7);
    const wrong = this.all.before.flatMap((good, i) => (!good && this.all.after[i] ? [i] : []));
    const order = wrong.map((dot) => [rng(), dot]).sort((a, b) => a[0] - b[0]);
    return order.map(([, dot], n) => ({
      dot,
      step: steps[Math.floor(rng() * steps.length)],
      from: (1 - FLIGHT) * Math.pow(n / (order.length - 1), 0.72), // a few first, then many
      bend: 0.5 - rng(),
    }));
  }
  draw() {
    const f = this.forest;
    const { g, width, height } = f;
    this.backdrop(g, width, height);
    const alpha = f.alpha;
    f.alpha = Math.min(alpha, this.out);
    f.draw();
    f.alpha = alpha;
    if (this.grid) this.drawGrid(g, width, height);
  }
  drawGrid(g, width, height) {
    const { before } = this.all;
    const a = ease(this.grid) * this.out;
    const pitch = (0.42 * width) / COLUMNS;
    const rows = before.length / COLUMNS;
    const left = 0.535 * width;
    const top = 0.5 * height - 0.12 * rows * pitch;
    const at = (i) => [left + ((i % COLUMNS) + 0.5) * pitch, top + (Math.floor(i / COLUMNS) + 0.5) * pitch];
    const landed = new Map(); // a dot, and how long ago
    if (this.flow) for (const { dot, from } of this.flights) if (this.flow >= from + FLIGHT) landed.set(dot, this.flow - from - FLIGHT);

    before.forEach((good, i) => {
      const [x, y] = at(i);
      const since = landed.get(i);
      const pop = since === undefined ? 0 : Math.max(0, 1 - since / 0.07);
      g.fillStyle = css(good || since !== undefined ? BLUE : RED, a);
      g.beginPath();
      g.arc(x, y, (0.35 + 0.16 * pop) * pitch, 0, 7);
      g.fill();
    });

    const right = before.filter(Boolean).length + landed.size;
    const size = 0.15 * height;
    const low = top - 0.075 * height;
    g.textAlign = "left";
    g.textBaseline = "alphabetic";
    g.font = `600 ${size}px ${SERIF}`;
    const start = before.filter(Boolean).length / before.length;
    g.fillStyle = css(mix(RED, BLUE, ease((right / before.length - start) / (1 - start))), a);
    g.fillText(right, left, low);
    const wide = g.measureText(right).width;
    g.font = `400 ${0.42 * size}px ${SERIF}`;
    g.fillStyle = css(GREY, a);
    g.fillText(`/ ${before.length}`, left + wide + 0.16 * size, low);

    if (!this.flow || this.flow >= 1) return;
    g.save();
    g.globalCompositeOperation = "lighter";
    for (const { dot, step, from, bend } of this.flights) {
      const now = (this.flow - from) / FLIGHT;
      if (now <= 0 || now >= 1) continue;
      const [x0, y0] = this.forest.place(this.forest.views[step].p);
      const [x1, y1] = at(dot);
      const [kx, ky] = [(x0 + x1) / 2, (y0 + y1) / 2 + bend * 0.7 * height];
      const glow = this.forest.glows[this.forest.search.nodes[step].verdict === 1 ? "right" : "wrong"];
      for (let tail = 0; tail < 8; tail++) {
        const t = ease(now - 0.035 * tail);
        if (t <= 0) continue;
        const x = (1 - t) ** 2 * x0 + 2 * t * (1 - t) * kx + t * t * x1;
        const y = (1 - t) ** 2 * y0 + 2 * t * (1 - t) * ky + t * t * y1;
        const r = 0.62 * pitch * (1 - tail / 9);
        g.globalAlpha = 0.9 * (1 - tail / 8) * a;
        g.drawImage(glow, x - r, y - r, 2 * r, 2 * r);
      }
    }
    g.restore();
  }
}
