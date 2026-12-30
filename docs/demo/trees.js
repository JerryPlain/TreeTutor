/* A real search tree: click a step, see its check and what it becomes. */
import { Forest } from "./forest.js";
import { $, make, mark, mathText, minus, onStage, still } from "./page.js";

/* the step in a few characters: its first calculation, else the start of what it is for */
function short(node) {
  if (node.answer !== null) return `answer ${node.answer}`;
  const claim = node.report.map((line) => line.split(/: (?:true|false)/i)).find((parts) => parts.length > 1);
  return claim ? minus(claim[0].replace(/\s*==\s*/, " = ").replaceAll("**", "^").replace(/\s*\*\s*/g, "·")) : node.goal;
}
const used = (node) => node.use === "correct" || node.use === "incorrect";

export function trees(all) {
  const canvas = $("treeCanvas");
  const forest = new Forest(canvas);
  const searches = all.map((tree) => {
    const nodes = [{ id: 0, parent: null, depth: 0, children: [], verdict: 0, outcome: 0, visits: 1, text: "" }];
    for (const step of tree.nodes) {
      const id = nodes.length;
      nodes.push({ ...step, id, depth: nodes[step.parent].depth + 1, children: [], visits: 1, text: short(step) });
      nodes[step.parent].children.push(id);
    }
    return { nodes, problem: tree, rounds: Math.max(...tree.nodes.map((node) => node.round)) };
  });
  let search, round, wait = 0;

  const grow = () => {
    round += 1;
    const fresh = search.nodes.filter((node) => node.round === round);
    const paths = fresh.filter((node) => !fresh.some((other) => other.id === node.parent)).map((node) => {
      const path = [node.id];
      for (let next = node; (next = search.nodes[next.children.find((id) => search.nodes[id].round === round)]); ) path.push(next.id);
      return path;
    });
    forest.show(search, paths, { inTurn: still ? 0 : 0.5 });
    for (const node of fresh) if (node.outcome) forest.views[node.id].told = 1;
    wait = 1.5;
  };
  const open = (which) => {
    search = searches[which];
    [...$("treePick").children].forEach((button, i) => button.classList.toggle("is-on", i === which));
    round = 0;
    const depth = Math.max(...search.nodes.map((node) => node.depth));
    forest.clear();
    Object.assign(forest, { shape: "flat", blend: 0, columns: depth, zoom: 0 });
    forest.rows = 0;
    forest.show(search, []);
    mathText($("treeProblem"), search.problem.problem);
    grow();
    const mistake = search.nodes.find((node) => node.use === "incorrect") || search.nodes[1];
    select(mistake.id);
  };
  const example = (node) => {
    const before = [];
    for (let i = node.parent; i; i = search.nodes[i].parent) before.unshift(search.nodes[i]);
    return before;
  };
  const select = (id) => {
    forest.selected = id;
    const node = search.nodes[id];
    const before = example(node);
    const step = make("p", "sheet__step");
    mathText(step, `${node.goal}\n${node.work}`);
    const reason = make("p");
    mathText(reason, node.reason);
    const tested = node.report.filter((line) => /: (true|false)/i.test(line));
    const calculator = make("p", "sheet__claims", ...(tested.length
      ? tested.flatMap((line) => {
        const right = /: true/i.test(line);
        return [make("code", "", line.replace(/: (true|false).*/i, "")), " ", make("b", right ? "ours" : "other", right ? "true" : "false"), make("br")];
      })
      : ["Nothing to calculate in this step."])); // prettier-ignore
    const verdict = node.verdict === 1 ? "correct" : "incorrect";
    const use = used(node)
      ? make("p", `sheet__use ${node.verdict === 1 ? "ours" : "other"}`, `Training example of ${node.verdict === 1 ? "a correct step" : "a mistake"}`)
      : make("p", "sheet__use", `Not used: ${node.use.replace("right", "correct")}`);
    const outcome = used(node)
      ? [make("p", "", `The reward model reads the problem${before.length ? `, the ${before.length === 1 ? "earlier step" : `${before.length} earlier steps`}` : ""} and this step. It learns to answer with the reason of the judge model and `), make("p", "sheet__answer", make("b", node.verdict === 1 ? "ours" : "other", `\\boxed{${verdict}}`))]
      : [make("p", "", "This step is not used, because a verdict in this solution may be wrong or because the step builds on a mistake.")];
    $("treeSheet").replaceChildren(
      make("h3", "", `Step ${node.depth}`), use, step,
      make("h4", "", "Calculator (SymPy)"), calculator,
      make("h4", "", "Judge model ", mark(node.verdict === 1), ` ${verdict}`), reason,
      make("h4", "", "Use for the training"), ...outcome,
    ); // prettier-ignore
    $("treeSheet").scrollTop = 0;
  };

  searches.forEach((entry, i) => {
    const button = make("button", "", `Problem ${i + 1}`);
    button.type = "button";
    button.onclick = () => open(i);
    $("treePick").append(button);
  });
  $("treeAgain").onclick = () => open(searches.indexOf(search));
  $("treeKept").onclick = () => {
    const on = $("treeKept").getAttribute("aria-pressed") !== "true";
    $("treeKept").setAttribute("aria-pressed", on);
  };
  canvas.onclick = (event) => {
    const id = forest.at(event.offsetX, event.offsetY, 60);
    if (id === null) return;
    $("treeHint").classList.add("is-done");
    select(id);
  };
  canvas.onkeydown = (event) => {
    const by = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!by) return;
    event.preventDefault();
    select(1 + ((forest.selected - 1 + by + search.nodes.length - 1) % (search.nodes.length - 1)));
  };
  open(0);
  onStage(canvas, (w, h, ratio) => forest.resize(w, h, ratio), (dt) => {
    wait -= dt;
    if (wait <= 0 && round < search.rounds) grow();
    forest.kept = $("treeKept").getAttribute("aria-pressed") === "true" ? new Set(search.nodes.filter(used).map((node) => node.id)) : null;
    const column = (0.86 * forest.width) / (forest.columns + 0.62);
    forest.frame = { x: 0.04, y: 0.05, w: 0.86, h: 0.87 };
    forest.sizes = Math.min(1, Math.max(0.6, column / 190));
    forest.words = column > 92 && forest.rowHeight > 34 ? 1 : 0;
    forest.advance(dt);
    forest.g.clearRect(0, 0, forest.width, forest.height);
    forest.draw();
  });
}
