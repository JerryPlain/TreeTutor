/* Look inside the search: how one decision is made, and what the other settings do to a tree. */
import { Forest } from "./forest.js";
import { Search, labelled, makeProblem, random, usableSteps } from "./mcts.js";
import { $, make, minus, onStage, still } from "./page.js";

/* ---- one decision: every candidate gets a bar, the longest bar wins */
export function decision() {
  const forest = new Forest($("whereTree"));
  const state = { seed: 13, busy: false };
  const c = () => +$("whereCuriosity").value;
  const names = ["First step", "Second step", "Third step", "Fourth step", "Fifth step"];

  const board = () => {
    const { search } = state;
    $("whereOut").textContent = c().toFixed(1);
    $("whereNext").disabled = state.busy || search.root.closed;
    if (search.root.closed) return $("whereSays").replaceChildren("All branches are finished. Choose a new problem.");
    const { node, scores } = search.select(c());
    forest.focus = new Set(search.ids(node));
    const longest = 2 + 3 * Math.sqrt(Math.log(search.root.visits + 1) / 2); // room for the largest bonus of the slider
    $("whereBars").replaceChildren(...scores.map(({ chosen, level }, depth) => {
      const rows = level.map(({ id, value, curiosity }) => {
        const bar = make("span", "where__bar");
        bar.style.setProperty("--value", `${(100 * (value + 1)) / longest}%`);
        bar.style.setProperty("--bonus", `${(100 * curiosity) / longest}%`);
        const row = make("div", `where__row${id === chosen ? " is-on" : ""}`, make("span", "", search.nodes[id].text), bar, make("span", "where__sum", minus((value + curiosity).toFixed(2))));
        row.title = `Q = ${minus(value.toFixed(2))}, N = ${search.nodes[id].visits}, exploration term ${curiosity.toFixed(2)}`;
        return row;
      });
      return make("div", "", make("h4", "", names[depth]), ...rows);
    }));
    const last = scores.at(-1);
    const picked = last.level.find((entry) => entry.id === last.chosen);
    const best = Math.max(...last.level.map((entry) => entry.value));
    const why = last.level.length === 1 ? "It is the only step that can still be continued there." : picked.value === best ? "It has the highest Q so far." : "Another step has a higher Q, but this one has been tried less often.";
    $("whereSays").replaceChildren("The next round continues from ", make("b", "", search.nodes[last.chosen].text), `. ${why}`);
  };
  const phase = (kind) => [...$("whereMoves").children].forEach((li, i) => li.classList.toggle("is-on", ["select", "expand", "solve", "backup"][i] === kind));
  const quiet = () => {
    for (const view of forest.views) if (view) view.note = null;
  };
  const start = () => {
    clearTimeout(state.timer);
    const search = new Search(makeProblem(random(state.seed), 5), { slips: 0.25, overlooks: 0, rounds: Infinity, wantRight: Infinity, wantWrong: Infinity, firstOfEqual: true }, state.seed);
    Object.assign(state, { search, moves: search.run(), busy: false });
    forest.clear();
    Object.assign(forest, { shape: "flat", blend: 0, columns: 5, rows: 0 });
    $("whereProblem").textContent = search.problem.text;
    forest.show(search, []);
    for (let round = 0; round < 2; ) {
      const { value: event } = state.moves.next();
      forest.play(search, event);
      if (event.kind === "backup") round += 1;
    }
    forest.pulses = [];
    quiet();
    phase(null);
    board();
  };
  const round = () => {
    const { search } = state;
    search.settings.exploration = c();
    state.busy = true;
    board();
    const step = () => {
      const { value: event, done } = state.moves.next();
      if (done) return finish();
      forest.play(search, event);
      phase(event.kind);
      const pause = still ? 300 : { select: 1300, expand: 1500, solve: 1900, backup: 1700 }[event.kind];
      state.timer = setTimeout(event.kind === "backup" ? finish : step, pause);
    };
    const finish = () => {
      state.busy = false;
      quiet();
      phase(null);
      board();
    };
    step();
  };
  $("whereNext").onclick = round;
  $("whereNew").onclick = () => {
    state.seed += 1;
    start();
  };
  $("whereCuriosity").oninput = () => !state.busy && board();
  start();
  onStage($("whereTree"), (w, h, ratio) => forest.resize(w, h, ratio), (dt) => {
    forest.frame = { x: 0.04, y: 0.05, w: 0.9, h: 0.9 };
    const column = (0.9 * forest.width) / 5.62;
    forest.sizes = Math.min(1, Math.max(0.5, Math.min((forest.rowHeight || 60) / 56, column / 128)));
    forest.words = column > 74 && forest.rowHeight > 30 ? 1 : 0;
    forest.advance(dt);
    forest.g.clearRect(0, 0, forest.width, forest.height);
    forest.draw();
  });
}

/* ---- three settings, three trees: each is grown anew at once */
export function dials() {
  const usual = { children: 3, slips: 0.25, overlooks: 0.1, rounds: 8, wantRight: Infinity, wantWrong: Infinity };
  const grow = (settings, seed, terms = 7) => {
    const search = new Search(makeProblem(random(seed), terms), { ...usual, ...settings }, seed);
    for (const _ of search.run()); // to the end
    return search;
  };
  /* the average tree: what is in it, and what becomes of its steps */
  const measure = (settings) => {
    const sum = { trees: 80, steps: 0, right: 0, ends: 0, kept: 0, mistakes: 0, made: 0, missed: 0, dropped: 0 };
    for (let i = 0; i < sum.trees; i++) {
      const search = grow(settings, 500 + i);
      const kept = labelled(search);
      sum.steps += search.nodes.length - 1;
      sum.right += search.count(1);
      sum.ends += search.count(1) + search.count(-1);
      sum.kept += kept.size;
      for (const node of search.nodes) {
        if (kept.has(node.id) && node.verdict === -1) sum.mistakes += 1;
        if (node.wrong) sum.made += 1;
        if (node.wrong && node.verdict === 1) sum.missed += 1;
        if (node.outcome && !usableSteps(search.path(node)).length) sum.dropped += 1;
      }
    }
    return sum;
  };
  const of = (part, whole) => Math.round((100 * part) / Math.max(1, whole));
  const settings = [
    { id: "K", key: "children", says: (m) => [`Eight rounds write `, make("b", "", `${Math.round(m.steps / m.trees)} steps`), ` on average. A larger K gives more steps to compare, but each of them has to be continued to an answer.`] },
    { id: "Slips", key: "slips", percent: true, says: (m) => [make("b", "ours", `${of(m.right, m.ends)}\u00a0%`), " of the answers are correct. Of 100 written steps, ", make("b", "other", `${of(m.mistakes, m.steps)}`), ` ${of(m.mistakes, m.steps) === 1 ? "becomes a training example of a mistake" : "become training examples of mistakes"}.${m.mistakes ? "" : " Without mistakes, the reward model has nothing to learn."}`] },
    { id: "Overlooks", key: "overlooks", percent: true, says: (m) => ["The judge model misses ", make("b", "gold", String(of(m.missed, m.made))), " of 100 mistakes. ", make("b", "", `${of(m.dropped, m.ends)}\u00a0%`), " of the solutions are not used, because their answer does not fit the verdicts."] },
  ]; // prettier-ignore
  for (const { id, key, percent, says } of settings) {
    const forest = new Forest($(`dial${id}`));
    const input = $(`in${id}`);
    let first = true;
    const change = () => {
      const v = +input.value;
      $(`out${id}`).textContent = percent ? `${Math.round(100 * v)} %` : v;
      const search = grow({ [key]: v }, 4);
      const { yaw } = forest;
      forest.clear();
      Object.assign(forest, { yaw, levels: 7, spin: still ? 0 : 0.08, frame: { x: 0.02, y: 0.04, w: 0.96, h: 0.94 }, sizes: 1.1 });
      forest.show(search, search.nodes.filter((node) => !node.children.length).map((node) => search.ids(node)), { inTurn: first && !still ? 0.2 : 0 });
      if (!first) for (const view of forest.views) if (view) view.grown = view.judged = 1;
      if (key === "overlooks") {
        forest.ringed = new Set(search.nodes.filter((node) => node.wrong && node.verdict === 1).map((node) => node.id));
        forest.kept = labelled(search);
        forest.keptMix = 1;
      }
      $(`says${id}`).replaceChildren(...says(measure({ [key]: v })));
      first = false;
    };
    input.oninput = change;
    change();
    onStage($(`dial${id}`), (w, h, ratio) => forest.resize(w, h, ratio), (dt) => {
      forest.advance(dt);
      forest.g.clearRect(0, 0, forest.width, forest.height);
      forest.draw();
    });
  }
}
