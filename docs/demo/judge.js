/* "Can you find the first mistake?": the visitor judges a solution, then sees what the model said before and after its
   fine-tuning. All test solutions are here, each of them one dot. */
import { $, make, mark, minus } from "./page.js";
import { random } from "./mcts.js";

const shown = (step) => minus(step.replace(/\\boxed\{(.*)\}/, "$1"));

export function judge({ solutions }) {
  const right = (s, when) => s[when].found === s.truth;
  const rng = random(5);
  const order = solutions.map((_, i) => [rng(), i]).sort((a, b) => a[0] - b[0]).map(([, i]) => i);
  // the first one shows what this is about; after it they come as they are shuffled
  const opening = order.findIndex((i) => solutions[i].truth >= 2 && !right(solutions[i], "before") && right(solutions[i], "after"));
  order.unshift(...order.splice(opening, 1));
  let at = 0;
  let current = order[0];
  let timer = 0;

  const grids = ["before", "after"].map((when) => {
    const grid = $(when === "before" ? "dotsBefore" : "dotsAfter");
    solutions.forEach((s, i) => {
      const dot = make("i", right(s, when) ? "ours" : "other");
      dot.dataset.i = i;
      grid.append(dot);
    });
    grid.onclick = ({ target }) => target.dataset.i && open(+target.dataset.i, true);
    const good = solutions.filter((s) => right(s, when)).length;
    grid.setAttribute("aria-label", `${good} of ${solutions.length} solutions judged rightly ${when} fine-tuning`);
    grid.parentElement.querySelector("b").textContent = good;
    return grid;
  });

  function open(i, told = false) {
    current = i;
    clearTimeout(timer);
    const s = solutions[i];
    for (const grid of grids) {
      grid.querySelector(".is-on")?.classList.remove("is-on");
      grid.children[i].classList.add("is-on");
    }
    $("spotProblem").textContent = minus(s.problem.replace(/^Compute |\.$/g, ""));
    $("spotRows").replaceChildren(...s.steps.map((step, k) => {
      const button = make("button", "spot__step", make("em", "", String(k + 1)), make("span", "", shown(step)));
      button.type = "button";
      button.onclick = () => tell(k);
      return make("li", "", button, make("span", "spot__said"), make("span", "spot__said"));
    }));
    $("spot").classList.remove("is-told");
    $("spotNone").disabled = false;
    $("spotTruth").textContent = "Which step is the first wrong one?";
    $("spotTruth").className = "spot__truth";
    $("spotQuotes").replaceChildren();
    if (told) tell(null);
  }

  /* pick: the step the visitor has chosen, -1 for "no mistake", null when a dot was opened */
  function tell(pick) {
    const s = solutions[current];
    if ($("spot").classList.contains("is-told")) return;
    $("spot").classList.add("is-told");
    $("spotNone").disabled = true;
    const rows = [...$("spotRows").children];
    const truth = s.truth < 0 ? "There is no mistake in this solution." : `The first mistake is in step ${s.truth + 1}.`;
    $("spotTruth").textContent = `${pick === null ? "" : pick === s.truth ? "Yes. " : "Not quite. "}${truth}`;
    $("spotTruth").classList.add("is-told");
    if (s.truth >= 0) rows[s.truth].classList.add("is-truth");
    const steps = [];
    rows.forEach((row, k) => {
      row.querySelector("button").disabled = true;
      ["before", "after"].forEach((when, side) => {
        const { found, answers } = s[when];
        if (k < answers.length) steps.push([k, () => row.children[side + 1].append(mark(found !== k))]);
      });
    });
    const quotes = ["before", "after"].map((when) => {
      const { found, answers } = s[when];
      const verdict = found < 0 ? "says every step is correct" : `says step ${found + 1} is wrong`;
      const good = right(s, when);
      const said = answers.at(-1).replace(/\s*\\boxed\{(\w+)\}\s*$/, "\n$1");
      return make("div", "", make("h4", "", when === "before" ? "Before" : "After"),
        make("p", "", `The model ${verdict}. `, make("b", good ? "ours" : "other", good ? "Right." : "Wrong.")),
        make("blockquote", "", minus(said))); // prettier-ignore
    });
    const run = () => {
      const next = steps.shift();
      if (!next) return $("spotQuotes").replaceChildren(...quotes);
      next[1]();
      timer = setTimeout(run, steps.length && steps[0][0] === next[0] ? 0 : 170);
    };
    run();
  }

  $("spotNone").onclick = () => tell(-1);
  $("spotNext").onclick = () => open(order[(at = (at + 1) % order.length)]);
  open(current);
}
