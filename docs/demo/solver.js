/* "Training the solver": eight real solutions to one problem with their rewards, and what the solver has learned. */
import { $, make, mark, minus, plain, thousands } from "./page.js";

/* What is rewarded, who checks the steps, colour and dashes of the line */
const REWARDS = {
  answer: ["the answer only", "", "var(--ink)", ""],
  both: ["+ share of correct steps", "reward model", "var(--gold)", ""],
  exact: ["+ share of correct steps", "exact check", "var(--gold)", "9 5"],
  far_exact: ["+ number of correct steps", "exact check", "var(--other)", "9 5"],
  work_prm: ["+ progress", "reward model", "var(--ours)", ""],
  work_both: ["+ progress", "reward model and calculator", "var(--ours)", "16 4 3 4"],
  work_exact: ["+ progress", "exact check", "var(--ours)", "9 5"],
  steps: ["only the share of correct steps", "reward model", "var(--text)", "2 5"],
};
const GOES_WRONG = ["no mistake", "stops too early", "wrong number", "wrong calculation"]; // as in solver.json
const COUNT = ["None", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "All"]; // of eight
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
/* One line of a solution: right, wrong, or not judged (null) */
const written = (step, verdict) => make("li", verdict === null ? "is-off" : "", verdict === null ? make("i") : mark(verdict), make("span", "", plain(step)));
const signed = (value) => `${value < -0.005 ? "−" : value > 0.005 ? "+" : ""}${Math.abs(value).toFixed(2)}`;

export function solver(data) {
  const lengths = Object.keys(data);
  let length = lengths.at(-1);
  let reward = "work";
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
  const way = (s) => Math.min(1, s.done[0] / s.done[1]); // how much of the problem the steps before the first mistake have done
  const worth = (s) => {
    if (reward === "answer") return +s.right;
    if (s.mistake < 0 && !s.right) return 0; // the reward model has missed a mistake
    return reward === "both" ? s.reward : +s.right + way(s);
  };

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
      button.setAttribute("aria-label", `Solution ${i + 1}: reward ${rewards[i].toFixed(2)}, ${signed(gain)} compared with the average`);
      button.onclick = () => {
        row = i;
        sheet();
      };
      return make("li", "", button);
    }));
    const right = solutions.filter((s) => s.right).length;
    // a solution that gives up early and still gets a high reward for its few correct steps
    const terms = problem.split(/[+-]/).length;
    const short = reward === "answer" ? -1 : solutions.findIndex((s) => !s.right && s.truth === s.steps.length - 1 && s.steps.length < terms / 2 && s.reward >= 0.75);
    $("groupSays").replaceChildren(
      ...(spread < 1e-6
        ? [make("b", "other", `All eight solutions get ${average.toFixed(2)}. `), "None is better than the average, so the solver learns nothing from this problem."]
        : [make("b", "", `The average is ${average.toFixed(2)}. `), `${right ? `${COUNT[right]} of the eight answers ${right > 1 ? "are" : "is"} correct. ` : "None of the eight answers is correct, but some solutions make their first mistake later than others. "}The solver will write the solutions above the average more often, and those below it less often.`]), // prettier-ignore
      ...(short < 0 ? [] : [make("span", reward === "both" ? "gold" : "ours", ` Solution ${short + 1} stops after ${solutions[short].steps.length - 1} steps${reward === "both" ? ` and still gets ${rewards[short].toFixed(2)}, although its answer is wrong` : `. These steps contain ${solutions[short].done[0] || "none"} of the ${solutions[short].done[1]} additions that the problem needs, so its reward is ${rewards[short].toFixed(2)}`}.`)]), // prettier-ignore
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
    const found = s.mistake < 0 ? "" : `The reward model finds a mistake in line ${s.mistake + 1}. `;
    const [work, needed] = [Math.min(...s.done), s.done[1]]; // additions done before it, and those that the problem needs
    const point = s.right ? "1 for the correct answer" : s.bare ? "0 for an answer outside the box" : "0 for the wrong answer";
    const says = s.bare && (reward === "answer" || s.mistake < 0)
      ? "The answer is correct, but it is not in the box that the prompt asks for. In the training, the reward is therefore 0."
      : reward === "answer"
      ? `Only the answer counts. It is ${s.right ? "correct, so the reward is 1" : "wrong, so the reward is 0"}.`
      : s.mistake < 0 && !s.right
        ? "The answer is wrong, but the reward model finds no mistake. It must have missed one, so the reward is 0."
        : reward === "both"
          ? `${found}The reward is ${s.reward.toFixed(2)}: ${point}, and ${found ? s.mistake : total}/${total} because ${found ? `${s.mistake || "none"} of the ${total} steps come before this line` : `the reward model accepts all ${total} steps`}.`
          : `${found}The reward is ${worth(s).toFixed(2)}: ${point}, and ${work}/${needed} because ${work === needed ? "all" : `${work || "none"} of the`} ${needed} additions that the problem needs are done ${found ? "before this line" : "without a mistake"}.`; // prettier-ignore
    const truth = reward === "answer" || s.truth === s.mistake ? "" : s.truth < 0 ? " In fact, there is no mistake." : ` In fact, the first mistake is in line ${s.truth + 1}.`;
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
  let learner = "work_both";

  function chart() {
    const { runs, updates } = data[length];
    const last = updates.at(-1);
    const x = (u) => left + ((right - left) * u) / last;
    const y = (v) => low - ((low - top) * v) / 100;
    const path = (run) => run.map((v, i) => `${i ? "L" : "M"}${x(updates[i]).toFixed(1)} ${y(v).toFixed(1)}`).join("");
    const kinds = Object.keys(REWARDS).filter((kind) => runs[kind]);
    $("learned").setAttribute("viewBox", `0 0 ${width} ${height}`);
    $("learned").innerHTML = `
      ${[0, 25, 50, 75, 100].map((v) => `<path class="grid" d="M${left} ${y(v)}H${right}"/><text x="${left - 9}" y="${y(v) + 5}" text-anchor="end">${v}</text>`).join("")}
      ${updates.map((u) => `<text x="${x(u)}" y="${low + 24}" text-anchor="middle">${u}</text>`).join("")}
      <text x="${right}" y="${height - 6}" text-anchor="end">updates of the solver</text>
      <path class="now" d="M${x(update)} ${top}V${low}"/>
      ${runs[learner].map((run) => `<path class="run" style="stroke:${REWARDS[learner][2]}" d="${path(run)}"/>`).join("")}
      ${[...kinds.filter((kind) => kind !== learner), learner].map((kind) => `<path class="mean" style="stroke:${REWARDS[kind][2]};stroke-width:${kind === learner ? 4.4 : 2.2};opacity:${kind === learner || kind === "answer" ? 1 : 0.38}" stroke-dasharray="${REWARDS[kind][3]}" d="${path(updates.map((_, i) => mean(runs[kind].map((run) => run[i]))))}"/>`).join("")}`;
    $("learners").replaceChildren(...kinds.map((kind) => {
      const now = mean(runs[kind].map((run) => run[updates.indexOf(update)]));
      const [name, checked, colour, dashes] = REWARDS[kind];
      const button = make("button");
      button.innerHTML = `<svg viewBox="0 0 30 8" aria-hidden="true"><path d="M1 4H29" fill="none" style="stroke:${colour};stroke-width:3" stroke-dasharray="${dashes}"/></svg>`;
      const bar = make("span", "learners__bar", ...data[length].mistakes[kind][updates.indexOf(update)].map((share) => Object.assign(make("i"), { style: `flex-grow:${share}` })));
      button.append(make("span", "", name, ...(checked ? [make("em", "", checked)] : [])), make("b", "", `${now.toFixed(0)} %`), bar);
      button.type = "button";
      button.setAttribute("aria-pressed", kind === learner);
      button.setAttribute("aria-label", `Reward for ${name}${checked ? `, checked by: ${checked}` : ""}: ${now.toFixed(0)} % correct answers. ${data[length].mistakes[kind][updates.indexOf(update)].map((share, i) => `${GOES_WRONG[i]}: ${share.toFixed(0)} %`).join(", ")}`);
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
    const several = run.runs[learner].length;
    $("solvedAll").textContent = ` of ${thousands(bits.length)} new problems solved${several > 1 ? ` in the first of ${several} runs` : ""}`;
    $("updateOut").textContent = update ? `after ${update} updates` : "before the training";
    $("testProblem").textContent = minus(problems[problem][0].replace(/^Compute |\.$/g, ""));
    $("testAnswer").textContent = minus(problems[problem][1]);
    const [steps, mistake, right] = solutions[learner][place][problem];
    $("testSolution").replaceChildren(...steps.map((step, k) => written(step, mistake < 0 || k <= mistake ? k !== mistake : null)));
    $("testSays").replaceChildren(make("b", right ? "ours" : "other", right ? "Correct answer." : "Wrong answer."), ` ${right ? (mistake < 0 ? "All steps are correct as well." : `Line ${mistake + 1} is wrong, however, so it was luck.`) : mistake < 0 ? "No step is wrong, but the end is missing." : `The first mistake is in line ${mistake + 1}.`}`); // prettier-ignore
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
  pick($("rewardPick"), [["answer", "Answer only"], ["both", "Answer + share of correct steps"], ["work", "Answer + progress"]], reward, (value) => {
    reward = value;
    group();
  });
  start();
}
