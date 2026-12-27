/* "Then it teaches the solver": eight real solutions to one problem with their rewards, and what the solver has learned. */
import { $, make, mark, minus, thousands } from "./page.js";

/* What the solver gets points for: name, colour and dashes of its line */
const REWARDS = {
  answer: ["the answer", "var(--ink)", ""],
  both: ["the answer and the steps", "var(--gold)", ""],
  exact: ["the answer and the steps, checked without any error", "var(--text)", "9 5"],
  steps: ["only the steps", "var(--text)", "2 5"],
};
const GOES_WRONG = ["no mistake", "stops too early", "a wrong number", "a wrong calculation"]; // as in solver.json
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const shown = (step) => minus(step.replace(/\\boxed\{(.*?)\}/, "$1").replace(/\*\*/g, ""));
/* One line of a solution: right, wrong, or not judged (null) */
const written = (step, verdict) => make("li", verdict === null ? "is-off" : "", verdict === null ? make("i") : mark(verdict), make("span", "", shown(step)));
const signed = (value) => `${value < -0.005 ? "−" : value > 0.005 ? "+" : ""}${Math.abs(value).toFixed(2)}`;

export function solver(data) {
  const lengths = Object.keys(data);
  let length = lengths.at(-1);
  let reward = "both";
  let at = 0; // which group of eight
  let row = 0; // which of the eight is open

  /* A group of buttons of which one is pressed */
  const pick = (place, options, chosen, choose) => {
    place.replaceChildren(...options.map(([value, words]) => {
      const button = make("button", "", words);
      button.type = "button";
      const press = (on) => {
        button.classList.toggle("is-on", on);
        button.setAttribute("aria-pressed", on);
      };
      press(value === chosen);
      button.onclick = () => {
        for (const other of place.children) other.press(other === button);
        choose(value);
      };
      return Object.assign(button, { press });
    }));
  };

  // ---- one group of eight
  const worth = (s) => reward === "answer" ? +s.right : s.reward;

  function group() {
    const { problem, solutions } = data[length].groups[at % data[length].groups.length];
    $("groupProblem").textContent = minus(problem.replace(/^Compute |\.$/g, ""));
    const rewards = solutions.map(worth);
    const average = mean(rewards);
    const spread = Math.max(...rewards.map((r) => Math.abs(r - average)));
    $("groupRows").replaceChildren(...solutions.map((s, i) => {
      const dots = make("span", "eight__steps");
      s.steps.forEach((_, k) => dots.append(make("i", reward === "answer" || (s.mistake >= 0 && k > s.mistake) ? "" : s.mistake === k ? "other" : "ours")));
      const gain = rewards[i] - average;
      const bar = make("span", `eight__bar ${gain < 0 ? "other" : "ours"}`, make("i"));
      bar.style.setProperty("--gain", spread ? gain / spread : 0);
      const button = make("button", "", make("em", "", String(i + 1)), dots, mark(s.right), make("b", "", rewards[i].toFixed(2)), bar, make("span", "eight__gain", signed(gain)));
      button.type = "button";
      button.setAttribute("aria-label", `Solution ${i + 1}: reward ${rewards[i].toFixed(2)}, ${signed(gain)} against the average`);
      button.onclick = () => {
        row = i;
        sheet();
      };
      return make("li", "", button);
    }));
    const right = solutions.filter((s) => s.right).length;
    // a solution that gives up early and still gets many points for its few right steps
    const terms = problem.split(/[+-]/).length;
    const short = solutions.findIndex((s) => reward === "both" && !s.right && s.truth === s.steps.length - 1 && s.steps.length < terms / 2 && s.reward >= 0.75);
    $("groupSays").replaceChildren(
      ...(spread < 1e-6
        ? [make("b", "other", `All eight get ${average.toFixed(2)}. `), "None is better than the average, so the solver learns nothing from this problem."]
        : [make("b", "", `The average is ${average.toFixed(2)}. `), `${right ? `${right} of the eight answers ${right > 1 ? "are" : "is"} right. ` : "None of the eight answers is right, but some went wrong later than others. "}The solver will write what is above the average more often, and what is below it less often.`]), // prettier-ignore
      ...(short < 0 ? [] : [make("span", "gold", ` Solution ${short + 1} stops after ${solutions[short].steps.length - 1} steps and still gets ${solutions[short].reward.toFixed(2)}: a trap, see below.`)]),
    );
    row = Math.min(row, solutions.length - 1);
    sheet();
  }

  /* The words of one solution, with the verdict on every step */
  function sheet() {
    const { solutions } = data[length].groups[at % data[length].groups.length];
    const s = solutions[row];
    [...$("groupRows").children].forEach((li, i) => li.classList.toggle("is-on", i === row));
    const lines = s.steps.map((step, k) => {
      const judged = reward !== "answer" && (s.mistake < 0 || k <= s.mistake);
      const line = written(step, judged ? k !== s.mistake : null);
      if (k === s.truth) line.classList.add("is-truth");
      return line;
    });
    const total = s.steps.length;
    const good = s.mistake < 0 ? total : s.mistake;
    const says = reward === "answer"
      ? `Only the answer counts: ${s.right ? "right, 1 point" : "wrong, 0 points"}.`
      : s.mistake < 0 && !s.right
        ? "The answer is wrong, but the reward model finds no mistake. So it has missed one, and the solution gets 0 points."
        : `${s.right ? "1 for the right answer" : "0 for the wrong answer"}, and ${good}/${total} for the ${good} of ${total} steps before the first mistake${s.mistake < 0 ? " (there is none)" : ""}: ${s.reward.toFixed(2)}.`; // prettier-ignore
    const truth = reward === "answer" || s.truth === s.mistake ? "" : s.truth < 0 ? " In truth there is no mistake." : ` In truth the first mistake is in line ${s.truth + 1}.`;
    $("groupSheet").replaceChildren(make("h3", "", `Solution ${row + 1}`), make("ol", "written", ...lines), make("p", "", says, make("b", "gold", truth)));
  }

  $("groupNext").onclick = () => {
    at += 1;
    row = 0;
    group();
  };

  // ---- what it has learned
  const [width, height, left, right, top, low] = [600, 400, 40, 578, 16, 344];
  let update = 0;
  let learner = "both";

  function chart() {
    const { runs, updates } = data[length];
    const last = updates.at(-1);
    const x = (u) => left + ((right - left) * u) / last;
    const y = (v) => low - ((low - top) * v) / 100;
    const path = (run) => run.map((v, i) => `${i ? "L" : "M"}${x(updates[i]).toFixed(1)} ${y(v).toFixed(1)}`).join("");
    const kinds = Object.keys(runs);
    $("learned").setAttribute("viewBox", `0 0 ${width} ${height}`);
    $("learned").innerHTML = `
      ${[0, 25, 50, 75, 100].map((v) => `<path class="grid" d="M${left} ${y(v)}H${right}"/><text x="${left - 9}" y="${y(v) + 5}" text-anchor="end">${v}</text>`).join("")}
      ${updates.map((u) => `<text x="${x(u)}" y="${low + 24}" text-anchor="middle">${u}</text>`).join("")}
      <text x="${right}" y="${height - 6}" text-anchor="end">updates of the solver</text>
      <path class="now" d="M${x(update)} ${top}V${low}"/>
      ${kinds.map((kind) => runs[kind].map((run) => `<path class="run" style="stroke:${REWARDS[kind][1]}" d="${path(run)}"/>`).join("")).join("")}
      ${kinds.map((kind) => `<path class="mean" style="stroke:${REWARDS[kind][1]};stroke-width:${kind === learner ? 4 : 2.4}" stroke-dasharray="${REWARDS[kind][2]}" d="${path(updates.map((_, i) => mean(runs[kind].map((run) => run[i]))))}"/>`).join("")}`;
    $("learners").replaceChildren(...kinds.map((kind) => {
      const now = mean(runs[kind].map((run) => run[updates.indexOf(update)]));
      const [name, colour, dashes] = REWARDS[kind];
      const button = make("button");
      button.innerHTML = `<svg viewBox="0 0 30 8" aria-hidden="true"><path d="M1 4H29" fill="none" style="stroke:${colour};stroke-width:3" stroke-dasharray="${dashes}"/></svg>`;
      const bar = make("span", "learners__bar", ...data[length].mistakes[kind][updates.indexOf(update)].map((share) => Object.assign(make("i"), { style: `flex-grow:${share}` })));
      button.append(make("span", "", name), make("b", "", `${now.toFixed(0)} %`), bar);
      button.type = "button";
      button.setAttribute("aria-pressed", kind === learner);
      button.setAttribute("aria-label", `Points for ${name}: ${now.toFixed(0)} % right answers. ${data[length].mistakes[kind][updates.indexOf(update)].map((share, i) => `${GOES_WRONG[i]}: ${share.toFixed(0)} %`).join(", ")}`);
      button.onclick = () => {
        learner = kind;
        learned();
      };
      return make("li", "", button);
    }));
  }

  $("wrongKey").replaceChildren(...GOES_WRONG.map((name) => make("span", "", make("i"), name)));

  let problem = 0;
  function learned() {
    const run = data[length];
    const { updates, solved, problems, solutions } = run;
    const place = updates.indexOf(update);
    chart();
    const bits = solved[learner][place];
    $("solved").replaceChildren(...[...bits].map((bit, i) => {
      const dot = make("i", bit === "1" ? "ours" : "other");
      if (i < problems.length) dot.dataset.i = i;
      if (i === problem) dot.classList.add("is-on");
      return dot;
    }));
    const count = [...bits].filter((bit) => bit === "1").length;
    $("solvedCount").textContent = count;
    $("solved").setAttribute("aria-label", `${count} of ${bits.length} problems solved after ${update} updates`);
    $("solvedAll").textContent = ` of ${thousands(bits.length)} new problems solved`;
    $("updateOut").textContent = update ? `after ${update} updates` : "before the training";
    $("testProblem").textContent = minus(problems[problem][0].replace(/^Compute |\.$/g, ""));
    $("testAnswer").textContent = minus(problems[problem][1]);
    const [steps, mistake, right] = solutions[learner][place][problem];
    $("testSolution").replaceChildren(...steps.map((step, k) => written(step, mistake < 0 || k <= mistake ? k !== mistake : null)));
    $("testSays").replaceChildren(make("b", right ? "ours" : "other", right ? "Right." : "Wrong."), ` ${right ? (mistake < 0 ? "Every step is right." : `But line ${mistake + 1} is not, so this was luck.`) : mistake < 0 ? "No step is wrong, but the end is missing." : `The first mistake is in line ${mistake + 1}.`}`); // prettier-ignore
  }
  $("solved").onclick = ({ target }) => {
    if (!target.dataset.i) return;
    problem = +target.dataset.i;
    learned();
  };
  $("testNext").onclick = () => {
    problem = (problem + 1) % data[length].problems.length;
    learned();
  };

  function start() {
    const { updates, groups, runs } = data[length];
    if (!runs[learner]) learner = "both";
    update = updates.at(-1);
    Object.assign($("updateIn"), { min: 0, max: updates.length - 1, step: 1, value: updates.length - 1 });
    // begin with a problem where right and wrong answers meet, if there is one
    const mixed = groups.findIndex(({ solutions }) => new Set(solutions.map((s) => s.right)).size > 1);
    [at, row, problem] = [Math.max(0, mixed), 0, 0];
    group();
    learned();
  }
  $("updateIn").oninput = () => {
    update = data[length].updates[+$("updateIn").value];
    learned();
  };
  pick($("lengthPick"), lengths.map((n) => [n, `${n} numbers`]), length, (value) => {
    length = value;
    start();
  });
  pick($("rewardPick"), [["answer", "Answer alone"], ["both", "Answer and steps"]], reward, (value) => {
    reward = value;
    group();
  });
  start();
}
