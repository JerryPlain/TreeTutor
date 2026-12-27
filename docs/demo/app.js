import { Film } from "./film.js";
import { COLOURS, Forest } from "./forest.js";
import { SETTINGS, Search, labelled, makeProblem, random, value } from "./mcts.js";

const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const minus = (text) => String(text).replace(/-/g, "−");
const css = (c) => `rgb(${c.join(" ")})`;
const span = (text, colour) => Object.assign(document.createElement("span"), { textContent: text, className: colour || "" });
document.documentElement.classList.add("js");

/* A canvas that is drawn while it can be seen. */
function onStage(canvas, resize, tick) {
  let last = 0, seen = false, width = 0, height = 0;
  const fit = () => {
    const box = canvas.parentElement.getBoundingClientRect();
    if (Math.abs(box.width - width) < 1 && Math.abs(box.height - height) < 1) return;
    [width, height] = [box.width, box.height];
    resize(width, height, Math.min(devicePixelRatio || 1, 2));
  };
  const loop = (now) => {
    if (!seen) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    fit();
    tick(dt);
    requestAnimationFrame(loop);
  };
  new IntersectionObserver(([entry]) => {
    const before = seen;
    seen = entry.isIntersecting;
    if (seen && !before) {
      last = performance.now();
      requestAnimationFrame(loop);
    }
  }).observe(canvas);
  fit();
}

/* ---- the film */
{
  const film = new Film($("film"), ({ title, line, phase }) => {
    $("filmTitle").textContent = title;
    $("filmLine").replaceChildren(...line.map(([text, colour]) => {
      const part = span(minus(text));
      if (colour !== COLOURS.grey) part.style.color = css(colour);
      return part;
    }));
    $("filmPhases").classList.toggle("is-on", phase >= 0);
    [...$("filmPhases").children].forEach((li, i) => li.classList.toggle("is-on", i === phase));
  });
  let playing = !still;
  const show = () => {
    $("filmPlay").textContent = playing ? "Pause" : "Play";
    $("filmPlay").setAttribute("aria-pressed", playing);
  };
  $("filmPlay").onclick = () => {
    playing = !playing;
    show();
  };
  show();
  onStage($("film"), (w, h, ratio) => film.resize(w, h, ratio), (dt) => {
    if (playing) film.advance(dt);
    film.draw();
  });
  if (still) for (let i = 0; i < 600; i++) film.advance(1 / 60);
  window.verdicttree = { film };
}

/* ---- the lab */
{
  const forest = new Forest($("labTree"));
  const lab = { seed: 7, playing: !still, pace: 0.8, wait: 0.4, shape: null, kept: false, picked: null };
  const limit = 420; // steps; beyond that the crown is only denser
  const settings = () => ({
    rounds: Infinity, wantRight: Infinity, wantWrong: Infinity,
    exploration: +$("sCuriosity").value, children: +$("sChildren").value, slips: +$("sSlips").value, overlooks: +$("sOverlooks").value,
  });
  const say = (phase, ...parts) => [...$("labPhases").children].forEach((li, i) => {
    li.classList.toggle("is-on", i === phase);
    if (i === phase) li.querySelector("p").replaceChildren(...parts);
  });
  const shapeTo = (shape) => {
    forest.setShape(shape);
    for (const button of $("labShape").children) button.classList.toggle("is-on", button.dataset.v === shape);
  };
  const count = () => {
    const { search } = lab;
    const parts = [span(`${search.nodes.length - 1} steps`), span(`right answers: ${search.count(1)}`, "right"), span(`wrong: ${search.count(-1)}`, "wrong")];
    if (lab.kept) {
      forest.kept = labelled(search);
      parts.push(span(`training data: ${forest.kept.size}`, "gold"));
    } else forest.kept = null;
    $("labCounts").replaceChildren(...parts);
  };
  const restart = (fresh = false) => {
    if (fresh) lab.seed += 1;
    lab.search = new Search(makeProblem(random(lab.seed), 6), settings(), lab.seed);
    lab.moves = lab.search.run();
    lab.wait = 0.4;
    lab.done = false;
    lab.shape = null;
    const { yaw, pitch } = forest;
    forest.clear();
    Object.assign(forest, { yaw, pitch, columns: 6, shape: "flat", blend: 0 });
    shapeTo("flat");
    forest.show(lab.search, []);
    $("labProblem").textContent = lab.search.problem.text;
    say(-1);
    for (const p of $("labPhases").querySelectorAll("p")) p.textContent = "";
    count();
    sync();
  };
  const sync = () => {
    $("labPlay").innerHTML = lab.playing && !lab.done
      ? '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2h3v12H4zM9 2h3v12H9z"/></svg>'
      : '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2l10 6-10 6z"/></svg>';
  };
  const move = () => {
    const { search } = lab;
    const next = search.nodes.length > limit ? { done: true } : lab.moves.next();
    if (next.done) {
      lab.done = true;
      forest.focus = new Set();
      for (const view of forest.views) if (view) view.note = null;
      say(-1);
      sync();
      return;
    }
    const event = next.value;
    forest.play(search, event, { quick: lab.pace < 0.5 });
    const nodes = event.paths.map((path) => search.nodes[path.at(-1)]);
    const say_ = [
      () => {
        const last = event.scores.at(-1);
        if (!last) return say(0, "Nothing has been tried yet, so start at the problem.");
        const best = last.level.find((entry) => entry.id === last.chosen);
        return say(0, "Best score: ", span(`${minus(best.value.toFixed(2))} + ${best.curiosity.toFixed(2)}`, "gold"), ` for “${search.nodes[last.chosen].text}”, value plus curiosity.`);
      },
      () => {
        const wrong = nodes.filter((node) => node.verdict === -1).length;
        const parts = [`${nodes.length} new ${nodes.length === 1 ? "step" : "steps"}: `, span(`${nodes.length - wrong} judged right`, "right"), ", ", span(`${wrong} wrong`, "wrong"), "."];
        const missed = nodes.filter((node) => node.wrong && node.verdict === 1).length;
        if (missed) parts.push(` The judge overlooked ${missed}.`);
        return nodes.length ? say(1, ...parts) : say(1, "Only steps that are already there.");
      },
      () => say(2, "Each new step is solved to the end."),
      () => {
        const right = nodes.filter((node) => node.outcome === 1).length;
        const steps = new Set(event.paths.flat()).size;
        return nodes.length
          ? say(3, "Answers: ", span(`${right} right`, "right"), ", ", span(`${nodes.length - right} wrong`, "wrong"), `. ${steps} steps update their value.`)
          : say(3, "Nothing new to pass back.");
      },
    ];
    say_[["select", "expand", "solve", "backup"].indexOf(event.kind)]();
    count();
    if (!lab.shape && forest.leaves > 9 && forest.shape === "flat") shapeTo("round");
    lab.wait += lab.pace * { select: 1.15, expand: 1, solve: 1.35, backup: 1.2 }[event.kind];
  };

  $("labPlay").onclick = () => {
    if (lab.done) {
      restart(true);
      lab.playing = true;
    } else lab.playing = !lab.playing;
    sync();
  };
  $("labStep").onclick = () => {
    lab.playing = false;
    if (lab.done) restart(true);
    move();
    sync();
  };
  $("labNew").onclick = () => restart(true);
  $("labKept").onclick = () => {
    lab.kept = !lab.kept;
    $("labKept").setAttribute("aria-pressed", lab.kept);
    count();
  };
  for (const button of $("labSpeed").children) button.onclick = () => {
    lab.pace = +button.dataset.v;
    lab.wait = Math.min(lab.wait, lab.pace);
    for (const other of $("labSpeed").children) other.classList.toggle("is-on", other === button);
  };
  for (const button of $("labShape").children) button.onclick = () => {
    lab.shape = button.dataset.v;
    shapeTo(lab.shape);
  };
  const shown = { sCuriosity: (v) => v.toFixed(1), sChildren: (v) => v, sSlips: (v) => `${Math.round(100 * v)} %`, sOverlooks: (v) => `${Math.round(100 * v)} %` };
  for (const [id, text] of Object.entries(shown)) {
    const output = $(id).parentElement.querySelector("output");
    const tell = () => (output.textContent = text(+$(id).value));
    $(id).oninput = tell;
    $(id).onchange = () => restart();
    tell();
  }

  // turn the crown, point at a step
  const canvas = $("labTree");
  let held = null;
  canvas.onpointerdown = (event) => {
    held = [event.clientX, event.clientY];
    lab.pointer = [event.offsetX, event.offsetY];
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointerup = canvas.onpointercancel = () => (held = null);
  canvas.onpointermove = (event) => {
    if (held && forest.shape === "round") {
      forest.yaw -= (event.clientX - held[0]) * 0.006;
      forest.pitch = Math.min(1.5, Math.max(0.25, forest.pitch + (event.clientY - held[1]) * 0.004));
      held = [event.clientX, event.clientY];
    }
    lab.pointer = [event.offsetX, event.offsetY];
  };
  canvas.onpointerleave = () => (lab.pointer = null);
  const point = () => {
    const id = lab.pointer ? forest.at(...lab.pointer) : null;
    const tip = $("labTip");
    tip.hidden = id === null;
    if (id === null) return;
    $("labHint").classList.add("is-done");
    const node = lab.search.nodes[id];
    const head = Object.assign(document.createElement("b"), { textContent: node.text });
    const lines = node.answer !== null
      ? [span(node.outcome === 1 ? "the right answer" : `wrong, it is ${minus(lab.search.problem.answer)}`, node.outcome === 1 ? "right" : "wrong")]
      : [`calculator: ${node.report}`, document.createElement("br"), "judge: ", span(node.verdict === 1 ? "right" : "wrong", node.verdict === 1 ? "right" : "wrong"), node.wrong && node.verdict === 1 ? " (overlooked)" : ""];
    tip.replaceChildren(head, ...lines, document.createElement("br"), `value ${minus(value(node).toFixed(2))} after ${node.visits} ${node.visits === 1 ? "visit" : "visits"}`);
    const [x, y] = forest.place(forest.views[id].p);
    tip.style.left = `${Math.max(8, Math.min(x + 16, forest.width - tip.offsetWidth - 8))}px`;
    tip.style.top = `${y + 20 + tip.offsetHeight > forest.height ? y - tip.offsetHeight - 14 : y + 16}px`;
  };

  restart();
  onStage(canvas, (w, h, ratio) => forest.resize(w, h, ratio), (dt) => {
    if (lab.playing && !lab.done) {
      lab.wait -= dt;
      for (let i = 0; i < 4 && lab.wait <= 0 && !lab.done; i++) move();
    }
    forest.frame = { x: 0.045, y: 0.12, w: 0.91, h: 0.83 };
    forest.spin = held ? 0 : 0.1;
    const column = (0.91 * forest.width) / 6.62;
    forest.sizes = forest.shape === "flat" ? Math.min(1, Math.max(0.42, (forest.rowHeight || 60) / 56), Math.max(0.6, column / 135)) : 1;
    forest.words = forest.shape === "flat" && forest.rowHeight > 40 && column > 100 ? 1 : 0;
    forest.advance(dt);
    forest.g.clearRect(0, 0, forest.width, forest.height);
    forest.draw();
    point();
  });
}

/* ---- search against independent solutions, with the same number of steps written */
{
  const setup = { slips: 0.2, overlooks: 0.05, rounds: Infinity, wantRight: Infinity, wantWrong: Infinity };
  const budget = 200;
  const grow = (seed) => {
    const problem = makeProblem(random(seed), 9);
    const tree = new Search(problem, setup, seed);
    for (const event of tree.run()) if (event.kind === "backup" && tree.nodes.length > budget) break;
    return [tree, new Search(problem, setup, seed + 100000).independent(tree.nodes.length - 1)];
  };
  // the same step after the same steps counts once
  const measure = (search) => {
    const found = new Map();
    for (const id of labelled(search)) {
      const words = search.path(search.nodes[id]).map((node) => node.text);
      found.set(words.join("|"), [words.slice(0, -1).join("|"), search.nodes[id].verdict]);
    }
    const all = [...found.values()];
    const right = new Set(all.filter(([, verdict]) => verdict === 1).map(([start]) => start));
    const mistakes = all.filter(([, verdict]) => verdict === -1);
    return [all.length, mistakes.length, mistakes.filter(([start]) => right.has(start)).length, search.nodes.length - 1];
  };

  const views = ["pairTree", "pairFlat"].map((id) => {
    const forest = new Forest($(id));
    forest.spin = 0.06;
    onStage($(id), (w, h, ratio) => forest.resize(w, h, ratio), (dt) => {
      forest.advance(still ? 0.05 : dt);
      forest.g.clearRect(0, 0, forest.width, forest.height);
      forest.draw();
    });
    return forest;
  });
  let seed = 3;
  const pair = () => {
    grow(seed).forEach((search, i) => {
      const forest = views[i];
      forest.clear();
      forest.spin = 0.06;
      forest.yaw = 0.4;
      forest.levels = 9;
      forest.frame = { x: 0.03, y: 0.03, w: 0.94, h: 0.94 };
      forest.show(search, search.nodes.filter((node) => !node.children.length).map((node) => search.ids(node)), { inTurn: 0.25 });
      forest.kept = labelled(search);
      const [labels, mistakes, , steps] = measure(search);
      $(["pairTreeText", "pairFlatText"][i]).textContent = `labelled ${labels} different steps out of ${steps}, ${mistakes} of them mistakes.`;
    });
    seed += 1;
  };
  pair();
  $("pairNew").onclick = pair;

  const totals = [[0, 0, 0, 0], [0, 0, 0, 0]];
  for (let i = 1; i <= 200; i++) grow(1000 + i).forEach((search, side) => measure(search).forEach((n, k) => (totals[side][k] += n)));
  const rates = totals.map((total) => total.slice(0, 3).map((n) => (100 * n) / total[3]));
  Object.assign((window.verdicttree ??= {}), { rates });
  [...$("toy").children].forEach((duel, k) => {
    const most = 1.25 * Math.max(rates[0][k], rates[1][k]);
    duel.querySelectorAll("p").forEach((p, side) => {
      p.querySelector("b").textContent = rates[side][k].toFixed(1);
      p.style.setProperty("--v", (100 * rates[side][k]) / most);
    });
  });
}

/* ---- the four cases of the label rule */
for (const svg of document.querySelectorAll(".cases svg")) {
  const { case: steps, answer, kept } = svg.dataset;
  svg.setAttribute("viewBox", "0 0 250 34");
  svg.setAttribute("aria-hidden", "true");
  const colour = (right) => `var(--${right ? "ours" : "other"})`;
  const mark = (x, right, r) => right
    ? `<path d="M${x - 0.42 * r} 17l${0.32 * r} ${0.34 * r} ${0.58 * r} ${-0.66 * r}"/>`
    : `<path d="M${x - 0.34 * r} ${17 - 0.34 * r}l${0.68 * r} ${0.68 * r}m0 ${-0.68 * r}l${-0.68 * r} ${0.68 * r}"/>`;
  const at = (i) => 14 + 46 * i;
  let drawing = "";
  [...steps, answer].forEach((bit, i) => {
    const right = bit === "1";
    const last = i === steps.length;
    const lit = i < +kept || (last && +kept === steps.length);
    const x = last ? 226 : at(i);
    if (i) drawing += `<path d="M${at(i - 1) + 12} 17H${x - (last ? 17 : 12)}" stroke="rgb(255 255 255 / 0.22)" stroke-width="2"/>`;
    drawing += `<g opacity="${lit || last ? 1 : 0.32}"><circle cx="${x}" cy="17" r="${last ? 15 : 10}" ${last ? `fill="none" stroke="${colour(right)}" stroke-width="2"` : `fill="${colour(right)}"`}/>` +
      `<g fill="none" stroke="${last ? colour(right) : "#0e141c"}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">${mark(x, right, last ? 14 : 11)}</g></g>`;
  });
  svg.innerHTML = drawing;
}

/* ---- bars run in when they come into view */
const bars = new IntersectionObserver((entries) => {
  for (const entry of entries) if (entry.isIntersecting) entry.target.classList.add("is-in");
}, { threshold: 0.4 }); // prettier-ignore
for (const duel of document.querySelectorAll(".duel")) bars.observe(duel);
