/* The film that opens the page and the README: a wrong answer, the search, the training data, the fine-tuning, and the
   model before and after. The problem and the tree are a toy, run here; the examples, the learning curve and the verdicts
   are those of scripts/small_experiment.py. The film runs on a clock of its own, so that scripts/figures/render_film.py
   can take it frame by frame. */
import { Search, labelled, makeProblem, problemOf, random, sum } from "./mcts.js";
import { COLOURS, Forest, SERIF } from "./forest.js";

export const CHAPTERS = ["The problem", "The search", "The training data", "The fine-tuning", "Before and after"];
const NUMBERS = [17, 25, -8, 14, -9, 6];
const CROWN = 26; // a seed: which problem, and how the solver slips
const { right: BLUE, wrong: RED, gold: GOLD, grey: GREY, ink: INK } = COLOURS;
const css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const minus = (text) => String(text).replace(/(^|[^a-z])-/g, "$1−");
const plain = (step) => step.replace(/The answer is \\boxed\{(.*)\}\./, "answer $1");
const ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
const thousands = (n) => Math.round(n).toLocaleString("en-US");

export class Film {
  /* data: judgements.json and training.json. told(caption) is called whenever the words change; without it the words are
     drawn on the canvas. */
  constructor(canvas, data, told = null) {
    this.forest = new Forest(canvas);
    this.told = told;
    this.small = false;
    this.brief = false; // only the titles, for a film that is shown small
    this.runs = 0; // how often it has been shown to the end
    const { solutions } = data.judgements;
    this.training = data.training;
    this.rows = data.training.examples.map(({ question, answer }) => {
      const [reason, verdict] = answer.split("\n\n");
      return { step: plain(question.split("\n").at(-1)), reason, right: !verdict.includes("incorrect") };
    });
    const right = (when) => (s) => s[when].found === s.truth;
    this.all = { before: solutions.map(right("before")), after: solutions.map(right("after")) };
    const shown = solutions.filter((s) => s.truth >= 2 && s.steps.length <= 6 && s.before.found !== s.truth && s.after.found === s.truth);
    this.solution = shown[0] || solutions[0];
    this.restart();
  }
  restart() {
    this.scene = this.script();
    this.wait = 0;
    this.chapter = -1;
    this.caption = { title: "", line: [], chapter: -1 };
    this.pan = 0; // the pipeline lies side by side: tree, examples, learning curve, one solution, all solutions
    this.table = this.curve = this.sheet = this.dots = 0; // how far each of them has come, 0 to 1
    this.scroll = 0;
    this.out = 1;
  }
  /* go on from the beginning of a chapter */
  jump(chapter) {
    this.restart();
    this.forest.clear();
    for (let i = 0; i < 6000 && this.chapter < chapter; i++) this.advance(1 / 30);
  }
  resize(width, height, ratio) {
    this.forest.resize(width, height, ratio);
    this.unit = width / 1280;
    this.small = width < 720;
    this.panel = this.small ? width : width / 2;
  }
  say(chapter, title, line = []) {
    if (typeof line === "string") line = [[line, GREY]];
    this.chapter = chapter;
    this.caption = { title, line, chapter };
    if (this.told) this.told(this.caption);
  }

  *script() {
    const f = this.forest;
    const calm = () => (f.focus = new Set());

    // ---- the answer is wrong, but where did it go wrong?
    f.clear();
    // a short calculation where there is little room
    const [problem, going, mended] = this.small || this.brief
      ? [problemOf(NUMBERS.slice(0, 3)), [42, 36, 36], [34, 34]]
      : [problemOf(NUMBERS), [42, 36, 50, 41, 47, 47], [34, 48, 39, 45, 45]];
    f.frame = { x: 0.05, y: this.small ? 0.36 : 0.3, w: 0.9, h: this.small ? 0.58 : 0.62 };
    [f.columns, f.rows] = [problem.terms.length, 3];
    f.words = 1;
    f.sizes = Math.max(0.76, this.unit * (this.brief ? 2.2 : 1.3));
    f.shape = "flat";
    f.blend = f.zoom = 0;
    const story = new Search(problem, {}, 1);
    const write = (parent, results) => {
      const ids = [];
      let node = parent;
      for (const result of results) {
        const [a, b, ...rest] = node.terms; // from left to right, with the given results
        const step = b === undefined
          ? { text: `answer ${a}`, terms: [a], answer: a }
          : { text: `${sum(a, b)} = ${result}`, terms: [result, ...rest], result, truth: a + b, answer: null }; // prettier-ignore
        node = story.add(node, step, "rollout");
        node.verdict = node.wrong ? -1 : 1;
        ids.push(node.id);
      }
      return ids;
    };
    const first = write(story.root, going);
    f.show(story, []);
    this.say(0, "A model solves a problem step by step.", [["Compute  ", GREY], [problem.text, INK]]);
    yield 0.4;
    for (const id of first) {
      f.show(story, [[id]], { judged: false });
      yield 0.26;
    }
    f.views[first.at(-1)].told = 1;
    yield 0.3;
    this.say(0, "The answer is wrong. Which step broke it?", [[`The right answer is ${problem.answer}. `, INK], ["The answer alone does not say where it went wrong.", GREY]]);
    for (const id of first) Object.assign(f.views[id], { note: "?", noteColour: GOLD });
    yield 2.4;

    // ---- go back, try another next step
    for (const id of first) f.views[id].note = null;
    this.say(1, "Go back and try another next step.", "One way works, the other does not: now the mistake shows.");
    f.focus = new Set([first[0]]);
    f.pulse([first[0]]);
    yield 0.6;
    const second = write(story.nodes[first[0]], mended);
    for (const id of second) {
      f.show(story, [[id]], { judged: false });
      yield 0.2;
    }
    f.views[second.at(-1)].told = 1;
    yield 0.4;
    calm();
    const [wrong, better] = [first[1], second[0]];
    Object.assign(f.views[wrong], { note: "false, it is 34", noteColour: RED });
    Object.assign(f.views[better], { note: "true", noteColour: BLUE });
    f.focus = new Set([wrong, better]);
    for (const id of [first[0], better, wrong, ...second.slice(1)]) f.judge([id]);
    yield 1.9;

    // ---- the same on a harder problem, on and on
    yield* this.over(0.35, (t) => (f.alpha = 1 - t));
    f.clear();
    [f.columns, f.rows, f.words] = [0, 0, 0];
    f.sizes = Math.max(0.72, this.unit);
    f.shape = "round";
    f.spin = 0.2;
    const wide = this.small ? { x: 0.02, y: 0.3, w: 0.96, h: 0.66 } : { x: 0.03, y: 0.235, w: 0.94, h: 0.75 };
    f.frame = wide;
    const large = new Search(makeProblem(random(CROWN), 10), { slips: 0.2, overlooks: 0.05, rounds: 60, wantRight: 999, wantWrong: 999 }, CROWN);
    f.levels = 10;
    f.show(large, []);
    const count = () => {
      const [steps, works, fails] = [large.nodes.length - 1, large.count(1), large.count(-1)];
      return [[`${steps} steps checked    `, INK], [`right answers: ${works}    `, BLUE], [`wrong: ${fails}`, RED]];
    };
    const title = "Do it over and over: tree search.";
    this.say(1, title);
    for (const event of large.run()) {
      f.play(large, event, { quick: true });
      if (event.kind === "backup") this.say(1, title, count());
      const pause = Math.max(0.055, 0.8 * 0.76 ** large.round); // slow at first, then faster and faster
      yield pause * { select: 0.25, expand: 0.2, solve: 0.4, backup: 0.15 }[event.kind];
    }
    calm();
    yield 0.7;

    // ---- what the checks and the answer agree on becomes training data
    const data = this.training;
    this.say(2, "Steps that are surely right or surely wrong are kept.", "Each one becomes an example to learn from. No human has labelled it.");
    f.kept = labelled(large);
    yield 1.1;
    const aside = this.small ? { ...wide, x: -0.98 } : { x: 0.015, y: 0.3, w: 0.44, h: 0.62 };
    yield* this.over(0.8, (t) => {
      f.frame = Object.fromEntries(Object.keys(wide).map((key) => [key, wide[key] + (aside[key] - wide[key]) * ease(t)]));
      f.zoom = 0; // follow the frame without a delay
      if (this.small) this.pan = ease(t);
      this.table = t;
    });
    this.aside = aside;
    yield* this.over(3, (t) => (this.scroll = 7 * t));

    // ---- a small model learns them
    this.say(3, `A small language model learns ${thousands(data.examples_total)} such examples.`, "It has to give the reason and the verdict. The curve shows how far off its answers are.");
    yield* this.over(0.9, (t) => {
      this.pan = (this.small ? 1 : 0) + ease(t);
      this.scroll = 7 + 1.5 * t;
    });
    yield* this.over(2.6, (t) => {
      this.curve = t;
      this.scroll = 8.5 + 5 * t;
    });
    yield 0.5;

    // ---- the same model, before and after
    const total = this.all.before.length;
    const [old, fresh] = ["before", "after"].map((when) => this.all[when].filter(Boolean).length);
    this.say(4, "Can it find the first mistake now?", "A new solution, and the same model before and after fine-tuning.");
    const from = this.pan;
    yield* this.over(1, (t) => (this.pan = from + (3 - from) * ease(t)));
    yield* this.over(2.6, (t) => (this.sheet = t));
    yield 1;
    this.say(4, `Before, ${old} of ${total} right. After, ${fresh}.`, "Each dot is a new solution. Right means: exactly the first wrong step, or that there is none.");
    if (this.small) yield* this.over(0.8, (t) => (this.pan = 3 + ease(t)));
    yield* this.over(2.2, (t) => (this.dots = t));
    yield 3;
    yield* this.over(0.5, (t) => (this.out = 1 - t));
  }
  *over(seconds, change) {
    for (let t = 0; t < seconds; t += 1 / 60) {
      change(t / seconds);
      yield 1 / 60;
    }
    change(1);
  }

  advance(dt) {
    this.wait -= dt;
    while (this.wait <= 1e-6) {
      const next = this.scene.next();
      if (next.done) {
        this.runs += 1;
        this.restart();
        continue;
      }
      this.wait += next.value;
    }
    this.forest.advance(dt);
  }

  /* ---- drawing */
  draw() {
    const { g, width, height } = this.forest;
    if (this.told) g.clearRect(0, 0, width, height);
    else this.backdrop(g, width, height);
    // the tree is the first panel; it leaves to the left
    const f = this.forest;
    const start = this.small ? 1 : 0;
    if (this.pan < start + 1) {
      const kept = f.frame;
      if (this.pan > start) f.frame = { ...kept, x: kept.x - ((this.pan - start) * this.panel) / width };
      f.alpha = this.pan > start ? 1 - ease((this.pan - start) * 1.4) : f.alpha;
      f.draw();
      f.frame = kept;
    }
    const top = this.small ? 0.33 * height : Math.max(158 * this.unit, (this.brief ? 0.27 : 0.235) * height);
    const panels = [null, this.drawTable, this.drawCurve, this.drawSheet, this.drawDots];
    g.save();
    panels.forEach((paint, i) => {
      const x = (i - this.pan) * this.panel;
      if (!paint || x <= -this.panel || x >= width) return;
      const inside = Math.min(1, 1 + x / this.panel, (width - x) / this.panel); // fades where it enters and leaves
      const edge = (this.small || this.brief ? 0.05 : 0.075) * this.panel;
      const box = { x: x + edge, y: top, w: this.panel - 2 * edge, h: height - top - 0.07 * height, a: ease(inside) * this.out };
      box.k = Math.min(box.w / 500, box.h / 372); // the size of the writing
      if (box.a > 0) paint.call(this, g, box);
    });
    g.restore();
    if (!this.told) this.words(g);
  }
  text(g, text, x, y, size, colour, { weight = 400, align = "left", a = 1, room = 0 } = {}) {
    g.font = `${weight} ${size}px ${SERIF}`;
    g.textAlign = align;
    g.textBaseline = "alphabetic";
    g.fillStyle = css(colour, a);
    const words = room ? this.forest.fitting(minus(text), room) : minus(text);
    g.fillText(words, x, y);
    return g.measureText(words).width;
  }
  line(g, x0, y0, x1, y1, a) {
    g.strokeStyle = css(INK, a);
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x0, y0);
    g.lineTo(x1, y1);
    g.stroke();
  }
  /* the examples: a table that keeps filling */
  drawTable(g, { x, y, w, h, k, a }) {
    a *= ease(this.table * 1.6);
    if (a <= 0) return;
    const row = 70 * k;
    const head = y + 22 * k;
    this.text(g, "a step", x, head, 19 * k, GREY, { a });
    this.text(g, "what to answer", x + 0.44 * w, head, 19 * k, GREY, { a });
    this.line(g, x, head + 13 * k, x + w, head + 13 * k, 0.25 * a);
    g.save();
    g.beginPath();
    g.rect(x - 4, head + 14 * k, w + 8, h - 36 * k);
    g.clip();
    const fits = Math.floor((h - 40 * k) / row);
    const at = this.scroll;
    for (let i = Math.max(0, Math.floor(at) - fits); i <= at; i++) {
      const { step, reason, right } = this.rows[i % this.rows.length];
      const age = at - i; // 0: it is just coming in at the bottom
      const place = Math.min(i, i - Math.max(0, at - fits + 1));
      const top = head + 14 * k + place * row;
      const there = a * ease(Math.min(1, age * 1.6)) * ease(Math.min(1, 1 + place));
      const colour = right ? BLUE : RED;
      this.text(g, step, x, top + 44 * k, 26 * k, INK, { a: there });
      this.text(g, reason, x + 0.44 * w, top + 30 * k, 19.5 * k, GREY, { a: there, room: 0.57 * w });
      this.text(g, right ? "correct" : "incorrect", x + 0.44 * w, top + 56 * k, 22 * k, colour, { weight: 600, a: there });
      this.line(g, x, top + row, x + w, top + row, 0.1 * there);
    }
    g.restore();
  }
  /* the learning curve */
  drawCurve(g, { x, y, w, h, k, a }) {
    const { loss } = this.training;
    const [left, right, top, low] = [x + 14 * k, x + w - 8 * k, y + 52 * k, y + Math.min(h, 400 * k) - 46 * k];
    this.text(g, "how far off its answers are (loss)", left, y + 22 * k, 19 * k, GREY, { a });
    this.line(g, left, low, right, low, 0.25 * a);
    this.text(g, "examples learned", right, low + 30 * k, 19 * k, GREY, { a, align: "right" });
    const most = Math.max(...loss);
    const at = (i) => [left + ((right - left) * i) / (loss.length - 1), low - ((low - top) * loss[i]) / most];
    const end = this.curve * (loss.length - 1);
    if (end <= 0) return;
    const path = new Path2D();
    path.moveTo(...at(0));
    for (let i = 1; i <= end; i++) path.lineTo(...at(i));
    const area = new Path2D(path);
    const [ex, ey] = at(Math.floor(end));
    area.lineTo(ex, low);
    area.lineTo(left, low);
    const shade = g.createLinearGradient(0, top, 0, low);
    shade.addColorStop(0, css(GOLD, 0.28 * a));
    shade.addColorStop(1, css(GOLD, 0.02 * a));
    g.fillStyle = shade;
    g.fill(area);
    g.strokeStyle = css(GOLD, a);
    g.lineWidth = 2.6 * k;
    g.lineJoin = "round";
    g.stroke(path);
    g.fillStyle = css(GOLD, a);
    g.beginPath();
    g.arc(ex, ey, 6 * k, 0, 7);
    g.fill();
  }
  mark(g, x, y, r, right, a) {
    g.fillStyle = css(right ? BLUE : RED, a);
    g.beginPath();
    g.arc(x, y, r, 0, 7);
    g.fill();
    g.strokeStyle = `rgba(14,20,28,${a})`;
    g.lineWidth = 0.24 * r;
    g.lineCap = "round";
    g.beginPath();
    const u = 0.4 * r;
    if (right) {
      g.moveTo(x - 1.05 * u, y + 0.05 * u);
      g.lineTo(x - 0.25 * u, y + 0.85 * u);
      g.lineTo(x + 1.15 * u, y - 0.8 * u);
    } else {
      g.moveTo(x - 0.85 * u, y - 0.85 * u);
      g.lineTo(x + 0.85 * u, y + 0.85 * u);
      g.moveTo(x + 0.85 * u, y - 0.85 * u);
      g.lineTo(x - 0.85 * u, y + 0.85 * u);
    }
    g.stroke();
  }
  /* one solution: the steps, and what the model says to each of them before and after */
  drawSheet(g, { x, y, w, h, k, a }) {
    const { problem, steps, truth, before, after } = this.solution;
    const row = Math.min(50 * k, (h - 108 * k) / steps.length);
    const [b, c] = [x + 0.68 * w, x + 0.9 * w];
    this.text(g, problem, x, y + 22 * k, 20 * k, GREY, { a });
    const head = y + 62 * k;
    this.text(g, "before", b, head, 19 * k, GREY, { a, align: "center" });
    this.text(g, "after", c, head, 19 * k, GREY, { a, align: "center" });
    this.line(g, x, head + 12 * k, x + w, head + 12 * k, 0.25 * a);
    const now = this.sheet * (steps.length + 1.4);
    steps.forEach((step, i) => {
      const middle = head + 12 * k + (i + 0.5) * row;
      const lit = i === truth ? ease(now - steps.length) : 0;
      if (lit) {
        g.fillStyle = css(GOLD, 0.16 * lit * a);
        g.fillRect(x - 8 * k, middle - row / 2 + 1, w + 16 * k, row - 1);
      }
      this.text(g, plain(step), x, middle + 8 * k, 24 * k, INK, { a });
      this.line(g, x, middle + row / 2, x + w, middle + row / 2, 0.1 * a);
      const there = ease((now - i) * 2) * a;
      if (there <= 0) return;
      for (const [{ found, answers }, at] of [[before, b], [after, c]]) {
        if (i < answers.length) this.mark(g, at, middle, 13 * k, found !== i, there);
      }
    });
    const told = ease(now - steps.length - 0.3) * a;
    if (told > 0) {
      const low = head + 12 * k + steps.length * row + 28 * k;
      for (const [{ found }, at] of [[before, b], [after, c]]) this.text(g, found === truth ? "right" : "wrong", at, low, 21 * k, found === truth ? BLUE : RED, { weight: 600, a: told, align: "center" });
      this.text(g, `the mistake is in step ${truth + 1}`, x, low, 19.5 * k, GOLD, { a: told });
    }
  }
  /* every solution one dot */
  drawDots(g, { x, y, w, k, a }) {
    const { before, after } = this.all;
    const columns = 20;
    const gap = 0.08 * w;
    const pitch = (w - gap) / 2 / columns;
    [["before", before, x], ["after", after, x + (w + gap) / 2]].forEach(([name, list, left], side) => {
      const shown = Math.floor(ease(Math.min(1, Math.max(0, this.dots * 1.5 - 0.5 * side))) * list.length);
      const right = list.slice(0, shown).filter(Boolean).length;
      this.text(g, name, left, y + 22 * k, 20 * k, GREY, { a });
      const wide = this.text(g, right, left, y + 78 * k, 52 * k, side ? BLUE : RED, { weight: 600, a: a * (shown ? 1 : 0.25) });
      this.text(g, `of ${list.length} right`, left + wide + 9 * k, y + 78 * k, 19 * k, GREY, { a });
      list.forEach((good, i) => {
        const lit = i < shown;
        g.fillStyle = lit ? css(good ? BLUE : RED, a) : css(INK, 0.13 * a);
        g.beginPath();
        g.arc(left + ((i % columns) + 0.5) * pitch, y + 104 * k + (Math.floor(i / columns) + 0.5) * pitch * 1.5, 0.36 * pitch, 0, 7);
        g.fill();
      });
    });
  }
  backdrop(g, width, height) {
    g.fillStyle = "#0e141c";
    g.fillRect(0, 0, width, height);
    const light = g.createRadialGradient(width / 2, height * 0.1, 0, width / 2, height * 0.1, width * 0.75);
    light.addColorStop(0, "#22374f");
    light.addColorStop(0.55, "#16212e");
    light.addColorStop(1, "#0e141c");
    g.fillStyle = light;
    g.fillRect(0, 0, width, height);
  }
  words(g) {
    const u = this.unit;
    const { title, line } = this.caption;
    this.text(g, title, 62 * u, (this.brief ? 100 : 82) * u, (this.brief ? 50 : 42) * u, INK, { weight: 600, a: 0.96 * this.out });
    if (this.brief) return;
    let x = 63 * u;
    for (const [part, colour] of line) x += this.text(g, part, x, 122 * u, 24 * u, colour === GREY ? [184, 194, 207] : colour, { a: this.out });
  }
}
