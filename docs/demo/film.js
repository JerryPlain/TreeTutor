/* The film that opens the page and the README: why to search, how the search works, what is kept. It runs on a clock of
   its own, so that scripts/figures/render_film.py can take it frame by frame. */
import { Search, labelled, makeProblem, problemOf, random, sum } from "./mcts.js";
import { COLOURS, Forest, SERIF } from "./forest.js";

const PROBLEM = problemOf([17, 25, -8, 14, -9, 6]);
export const PHASES = ["Select", "Expand and check", "Solve on", "Pass back"];
const CROWN = 26; // a seed: which problem, and how the solver slips
const { right: BLUE, wrong: RED, gold: GOLD, grey: GREY, ink: INK } = COLOURS;
const css = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const minus = (text) => text.replace(/-/g, "−");

export class Film {
  /* told(caption) is called whenever the words change; without it the words are drawn on the canvas */
  constructor(canvas, told = null) {
    this.forest = new Forest(canvas);
    this.told = told;
    this.small = false;
    this.runs = 0; // how often it has been shown to the end
    this.restart();
  }
  restart() {
    this.scene = this.script();
    this.wait = 0;
    this.caption = { title: "", line: [], phase: -1 };
    this.age = 0;
    this.time = 0;
    this.over = false;
  }
  resize(width, height, ratio) {
    this.forest.resize(width, height, ratio);
    this.unit = width / 1280;
    this.small = width < 720;
  }
  frame(columns = 0, rows = 0, scale = 1) {
    const f = this.forest;
    f.frame = { x: 0.05, y: this.small ? 0.36 : 0.27, w: 0.9, h: this.small ? 0.58 : 0.7 };
    [f.columns, f.rows] = [columns, rows];
    f.words = this.small ? 0 : 1;
    f.sizes = Math.max(0.72, this.unit * scale);
  }
  say(title, line = [], phase = -1) {
    if (typeof line === "string") line = [[line, GREY]];
    if (title !== this.caption.title || phase !== this.caption.phase) this.age = 0;
    this.caption = { title, line, phase };
    if (this.told) this.told(this.caption);
  }

  *script() {
    const f = this.forest;
    const start = { focus: () => (f.focus = new Set()) };

    // ---- why: the answer is wrong, but where did it go wrong?
    f.clear();
    this.frame(6, 3, 1.3);
    f.shape = "flat";
    f.blend = 0;
    f.zoom = 0;
    const story = new Search(PROBLEM, {}, 1);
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
    const first = write(story.root, [42, 36, 50, 41, 47, 47]);
    f.show(story, []);
    this.say("A model solves a problem step by step.", [["Compute  ", GREY], [PROBLEM.text, INK]]);
    yield 0.5;
    for (const id of first) {
      f.show(story, [[id]], { judged: false });
      yield 0.3;
    }
    yield 0.3;
    f.views[first.at(-1)].told = 1;
    this.say("The answer is wrong. Which step broke it?", [["The right answer is 45. ", INK], ["The answer alone does not say where it went wrong.", GREY]]);
    for (const id of first) Object.assign(f.views[id], { note: "?", noteColour: GOLD });
    yield 2.2;

    // ---- go back, try another next step
    for (const id of first) f.views[id].note = null;
    this.say("Go back and try another next step.", "Same start, one step apart.");
    f.focus = new Set([first[0]]);
    f.pulse([first[0]]);
    yield 0.9;
    const second = write(story.nodes[first[0]], [34, 48, 39, 45, 45]);
    for (const id of second) {
      f.show(story, [[id]], { judged: false });
      yield 0.26;
    }
    f.views[second.at(-1)].told = 1;
    yield 0.6;
    start.focus();
    this.say("Now the mistake shows.", "One way works, the other does not. A calculator and a language model check every step.");
    const [wrong, better] = [first[1], second[0]];
    Object.assign(f.views[wrong], { note: "false, it is 34", noteColour: RED });
    Object.assign(f.views[better], { note: "true", noteColour: BLUE });
    f.focus = new Set([wrong, better]);
    for (const id of [first[0], better, wrong, ...second.slice(1)]) f.judge([id]);
    yield 2.4;

    // ---- the algorithm, one phase at a time
    yield* this.fade(0, 0.45);
    f.clear();
    this.frame(6, 7);
    f.shape = "flat";
    f.blend = 0;
    f.alpha = 0;
    const small = new Search(PROBLEM, { slips: 0.3, overlooks: 0, rounds: 3, wantRight: 99, wantWrong: 99 }, 68);
    f.show(small, []);
    const title = "Where to look next? Tree search decides.";
    this.say(title, "Monte Carlo tree search repeats four moves.");
    yield* this.fade(1, 0.3);
    const words = {
      select: [["Follow the best score: ", GREY], ["value so far + curiosity", GOLD], [" about steps seldom tried.", GREY]],
      expand: "Write other next steps, and check each one at once.",
      solve: "From each new step, solve to the end. Is the answer right?",
      backup: "Every step on the way learns how it went from there.",
    };
    const pace = [
      { select: 0.1, expand: 0.5, solve: 1.3, backup: 0.6 },
      { select: 2.4, expand: 1.6, solve: 2, backup: 2 },
      { select: 0.7, expand: 0.6, solve: 1.4, backup: 1 },
    ];
    for (const event of small.run()) {
      f.play(small, event);
      if (small.round > 1) this.say(title, words[event.kind], Object.keys(words).indexOf(event.kind));
      yield pace[small.round - 1][event.kind];
    }

    // ---- a harder problem
    yield* this.fade(0, 0.45);
    f.clear();
    this.frame();
    f.words = 0;
    f.alpha = 1;
    this.say("A harder problem, a bigger tree.");
    f.shape = "round";
    f.spin = 0.2;
    f.frame = this.small ? { x: 0.02, y: 0.3, w: 0.96, h: 0.66 } : { x: 0.03, y: 0.235, w: 0.94, h: 0.75 };
    const large = new Search(makeProblem(random(CROWN), 10), { slips: 0.2, overlooks: 0.05, rounds: 60, wantRight: 999, wantWrong: 999 }, CROWN);
    f.levels = 10;
    f.show(large, []);
    const count = () => {
      const [steps, works, fails] = [large.nodes.length - 1, large.count(1), large.count(-1)];
      return [[`${steps} steps checked    `, INK], [`right answers: ${works}    `, BLUE], [`wrong: ${fails}`, RED]];
    };
    for (const event of large.run()) {
      f.play(large, event, { quick: true });
      if (event.kind === "backup") this.say("A harder problem, a bigger tree.", count());
      const pause = Math.max(0.09, 0.9 * 0.82 ** large.round); // slow at first, then faster and faster
      yield pause * { select: 0.25, expand: 0.2, solve: 0.4, backup: 0.15 }[event.kind];
    }
    start.focus();
    yield 1;

    // ---- what is kept
    f.kept = labelled(large);
    const mistakes = [...f.kept].filter((id) => large.nodes[id].verdict === -1).length;
    this.say("Keep only what the checks and the answer agree on.", [[`${f.kept.size - mistakes} correct steps `, BLUE], [`and ${mistakes} mistakes `, RED], ["to train a model that judges reasoning.", GREY]]);
    yield 3.4;
    yield* this.fade(0, 0.6);
    this.over = true;
    yield 0.1;
  }
  *fade(to, seconds) {
    const from = this.forest.alpha;
    for (let t = 0; t < seconds; t += 1 / 30) {
      this.forest.alpha = from + ((to - from) * t) / seconds;
      yield 1 / 30;
    }
    this.forest.alpha = to;
  }

  advance(dt) {
    this.time += dt;
    this.age += dt;
    this.wait -= dt;
    while (this.wait <= 0) {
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
  draw() {
    const { g, width, height } = this.forest;
    if (this.told) g.clearRect(0, 0, width, height);
    else this.backdrop(g, width, height);
    this.forest.draw();
    if (!this.told) this.words(g);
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
    const { title, line, phase } = this.caption;
    const shown = this.forest.alpha < 1 && this.over ? this.forest.alpha : 1;
    g.save();
    g.textAlign = "left";
    g.textBaseline = "alphabetic";
    g.fillStyle = css(INK, 0.96 * shown);
    g.font = `600 ${42 * u}px ${SERIF}`;
    g.fillText(title, 62 * u, 82 * u);
    let x = 63 * u;
    g.font = `400 ${24 * u}px ${SERIF}`;
    for (const [text, colour] of line) {
      g.fillStyle = css(colour === GREY ? [184, 194, 207] : colour, shown);
      g.fillText(minus(text), x, 122 * u);
      x += g.measureText(text).width;
    }
    if (phase >= 0) {
      x = 63 * u;
      PHASES.forEach((name, i) => {
        g.font = `${i === phase ? 600 : 400} ${22 * u}px ${SERIF}`;
        g.fillStyle = i === phase ? css(GOLD, 1) : css(GREY, 0.75);
        g.fillText(`${i + 1}  ${name}`, x, 168 * u);
        g.font = `600 ${22 * u}px ${SERIF}`;
        const w = g.measureText(`${i + 1}  ${name}`).width;
        if (i === phase) g.fillRect(x, 178 * u, w, 2.5 * u);
        x += w + 46 * u;
      });
    }
    g.restore();
  }
}
