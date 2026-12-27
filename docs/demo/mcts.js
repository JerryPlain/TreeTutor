/* The search of src/verdicttree/search.py and the label rule of dataset.py, in JavaScript, with a toy in place of the
   language model: it adds up a row of numbers, two at a time and in any order, and now and then slips. */

export function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (rng, list) => list[Math.floor(rng() * list.length)];
const sign = (n) => String(n).replace("-", "−");
export const sum = (a, b) => `${sign(a)} ${b < 0 ? "−" : "+"} ${Math.abs(b)}`;

export function makeProblem(rng, length) {
  const terms = Array.from({ length }, (_, i) => (i && rng() < 0.4 ? -1 : 1) * (2 + Math.floor(rng() * 28)));
  return problemOf(terms);
}
export function problemOf(terms) {
  const text = terms.slice(1).reduce((all, term) => `${all} ${term < 0 ? "−" : "+"} ${Math.abs(term)}`, String(terms[0]));
  return { terms, text, answer: terms.reduce((a, b) => a + b, 0) };
}

export const SETTINGS = {
  rounds: 8, children: 3, maxDepth: 40, exploration: 1.414, outcomeWeight: 1, decay: 0.9, wantRight: 3, wantWrong: 3,
  slips: 0.2, overlooks: 0.1, // of the toy solver and of the judge
  firstOfEqual: false, // among equal scores: draw one, as the repository does, or take the first, so that it can be foretold
};

/* For each step of a solution, how well it went from there: the later verdicts and the final outcome. */
export function returns(verdicts, outcome, weight) {
  return verdicts.map((_, i) => {
    const later = verdicts.slice(i + 1);
    if (!later.length) return outcome;
    return (later.reduce((a, b) => a + b, 0) / later.length + weight * outcome) / (1 + weight);
  });
}

export const value = (node) => (node.visits ? node.total / node.visits : 0);

export class Search {
  constructor(problem, settings, seed) {
    this.problem = problem;
    this.settings = { ...SETTINGS, ...settings };
    this.rng = random(seed);
    this.nodes = [{ id: 0, parent: null, depth: 0, children: [], visits: 1, total: 0, expanded: false, closed: false,
      verdict: 0, outcome: 0, terms: problem.terms, answer: null, text: "", report: "" }];
    this.round = 0;
  }
  get root() {
    return this.nodes[0];
  }
  path(node) {
    const steps = [];
    for (; node.parent !== null; node = this.nodes[node.parent]) steps.unshift(node);
    return steps;
  }
  count(outcome) {
    return this.nodes.filter((node) => node.outcome === outcome).length;
  }

  /* ---- the toy solver, its checks */
  propose({ terms }) {
    if (terms.length === 1) return { text: `answer ${sign(terms[0])}`, terms, answer: terms[0] };
    const i = Math.floor(this.rng() * (terms.length - 1));
    const j = i + 1 + Math.floor(this.rng() * (terms.length - 1 - i));
    const truth = terms[i] + terms[j];
    const result = this.rng() < this.settings.slips ? truth + pick(this.rng, [-10, -2, -1, 1, 2, 10]) : truth;
    const left = terms.filter((_, k) => k !== j);
    left[i] = result;
    return { text: `${sum(terms[i], terms[j])} = ${sign(result)}`, terms: left, result, truth, answer: null };
  }
  add(parent, step, born) {
    const wrong = step.answer === null && step.result !== step.truth;
    const node = { ...step, id: this.nodes.length, parent: parent.id, depth: parent.depth + 1, children: [], born, round: this.round,
      expanded: false, closed: false, wrong,
      tool: step.answer !== null ? "unknown" : wrong ? "refuted" : "confirmed",
      report: step.answer !== null ? "nothing to calculate" : wrong ? `false, it is ${sign(step.truth)}` : "true",
      verdict: wrong && this.rng() >= this.settings.overlooks ? -1 : 1,
      outcome: step.answer === null ? 0 : step.answer === this.problem.answer ? 1 : -1 };
    node.visits = 1;
    node.total = node.verdict; // the step's own verdict is its first piece of evidence
    this.nodes.push(node);
    parent.children.push(node.id);
    return node;
  }

  /* ---- one round after the other; every phase is handed out as it happens */
  *run() {
    const s = this.settings;
    while (this.round < s.rounds && !this.root.closed) {
      if (this.count(1) >= s.wantRight && this.count(-1) >= s.wantWrong) break;
      this.round += 1;
      const { node, scores } = this.select();
      yield { kind: "select", paths: [this.ids(node)], node: node.id, scores };
      const fresh = this.expand(node);
      yield { kind: "expand", paths: fresh.map((child) => [child.id]), node: node.id };
      const paths = fresh.map((child) => this.rollOut(child));
      yield { kind: "solve", paths: paths.map((path) => path.slice(1).map((n) => n.id)), node: node.id };
      for (const path of paths) this.backUp(path);
      this.close();
      yield { kind: "backup", paths: paths.map((path) => this.ids(path.at(-1))), node: node.id };
    }
  }
  ids(node) {
    return this.path(node).map((n) => n.id);
  }
  /* the plain alternative: solutions from scratch, one after the other, until this many steps are written */
  independent(steps) {
    while (this.nodes.length - 1 < steps) {
      let node = this.root;
      while (node.answer === null) node = this.add(node, this.propose(node), "rollout");
    }
    return this;
  }
  /* walk down by the best score; it changes nothing, so it can also be asked what another curiosity would do */
  select(exploration = this.settings.exploration) {
    let node = this.root;
    const scores = [];
    while (node.expanded) {
      const bonus = exploration * Math.sqrt(Math.log(node.visits + 1));
      const level = node.children.map((i) => this.nodes[i]).filter((child) => !child.closed)
        .map((child) => ({ id: child.id, value: value(child), curiosity: bonus / Math.sqrt(child.visits + 1) }));
      const top = Math.max(...level.map((e) => e.value + e.curiosity));
      const best = level.filter((e) => e.value + e.curiosity === top);
      node = this.nodes[(this.settings.firstOfEqual ? best[0] : pick(this.rng, best)).id];
      scores.push({ chosen: node.id, level });
    }
    return { node, scores };
  }
  rollOut(start) {
    const path = [start];
    while (path.at(-1).answer === null && path.at(-1).depth < this.settings.maxDepth) {
      path.push(this.add(path.at(-1), this.propose(path.at(-1)), "rollout"));
    }
    return path;
  }
  expand(node) {
    node.expanded = true;
    const known = new Set(node.children.map((i) => this.nodes[i].text));
    const fresh = [];
    for (let i = Math.max(1, this.settings.children - node.children.length); i > 0; i--) {
      const step = this.propose(node);
      if (known.has(step.text)) continue; // the same step twice would only split its statistics
      known.add(step.text);
      fresh.push(this.add(node, step, "expansion"));
    }
    return fresh;
  }
  backUp(path) {
    const results = returns(path.map((n) => n.verdict), path.at(-1).outcome, this.settings.outcomeWeight);
    path.forEach((step, i) => {
      step.visits += 1;
      step.total += results[i];
    });
    let share = (path[0].verdict + results[0]) / 2;
    for (let node = path[0]; node.parent !== null; ) {
      node = this.nodes[node.parent];
      share *= this.settings.decay;
      node.visits += 1;
      node.total += share;
    }
  }
  close() {
    for (const node of this.nodes.slice().reverse()) {
      node.closed = node.answer !== null || node.depth >= this.settings.maxDepth ||
        (node.expanded && node.children.every((i) => this.nodes[i].closed));
    }
  }
}

/* Which steps of a finished solution can be trusted: only those of a solution whose verdicts fit its answer. */
export function usableSteps(path) {
  const verdicts = path.map((node) => node.verdict);
  const right = path.at(-1).outcome === 1;
  const first = verdicts.indexOf(-1);
  let steps = [];
  if (right && first < 0) steps = path;
  if (!right && first >= 0) steps = path.slice(0, first + 1);
  return steps.some((node) => node.verdict === 0) ? [] : steps;
}
export function labelled(search) {
  const kept = new Set();
  for (const node of search.nodes) {
    if (!node.outcome) continue;
    for (const step of usableSteps(search.path(node))) if (!(step.tool === "refuted" && step.verdict === 1)) kept.add(step.id);
  }
  return kept;
}
