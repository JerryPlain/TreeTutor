/* "Yes/no questions": one question before the training and after it, with a reward for the answer only or for the progress as well. */
import { lineChart } from "./chart.js";
import { $, make, mark, minus, plain } from "./page.js";

const REWARDS = [["both", "answer and progress", "var(--ours)"], ["answer", "answer only", "var(--other)"]]; // prettier-ignore
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

export function luck(data) {
  const { problems, before, after, updates, shares } = data;
  let at = data.first;
  let run = 0; // which of the training runs

  const button = (words, label, pressed) => {
    const element = make("button", "", words);
    element.type = "button";
    element.setAttribute("aria-label", label);
    element.onclick = pressed;
    return element;
  };
  const press = (place, chosen) =>
    [...place.children].forEach((element, i) => {
      element.classList.toggle("is-on", i === chosen);
      element.setAttribute("aria-pressed", i === chosen);
    });
  const go = (to) => {
    at = (to + problems.length) % problems.length;
    show();
  };
  $("luckPick").replaceChildren(...problems.map((_, i) => button(String(i + 1), `Question ${i + 1}`, () => go(i))));
  $("luckBack").onclick = () => go(at - 1);
  $("luckNext").onclick = () => go(at + 1);
  $("luckRun").replaceChildren(...after.both.map((_, i) => button(`Run ${i + 1}`, `Training run ${i + 1}`, () => ((run = i), show()))));

  /* A solution, checked line by line. What follows the first mistake is dim, because it builds on it. */
  function solution(name, [steps, wrong, right]) {
    $(`luck${name}Steps`).replaceChildren(...steps.map((step, i) => {
      const judged = wrong < 0 || i <= wrong;
      return make("li", judged ? "" : "is-off", judged ? mark(i !== wrong) : make("i"), make("span", "", plain(step)));
    }));
    const words = right
      ? wrong < 0 ? ["Correct answer,", " and every line is correct."] : ["Correct answer by luck.", ` Line ${wrong + 1} is wrong.`] // prettier-ignore
      : wrong < 0 ? ["No answer.", ""] : ["Wrong answer.", ` The first mistake is in line ${wrong + 1}.`]; // prettier-ignore
    const says = $(`luck${name}Says`);
    says.className = `luck__says ${right && wrong < 0 ? "ours" : right ? "gold" : "other"}`;
    says.replaceChildren(make("b", "", words[0]), words[1]);
  }

  function show() {
    press($("luckPick"), at);
    press($("luckRun"), run);
    const [text, answer] = problems[at];
    $("luckProblem").textContent = minus(text);
    $("luckAnswer").textContent = answer;
    solution("Before", before[at]);
    solution("Answer", after.answer[run][at]);
    solution("Both", after.both[run][at]);
  }
  show();

  const chart = (place, measure, label, flat = []) =>
    lineChart($(place), {
      label,
      x: { from: updates[0], to: updates.at(-1), ticks: updates.map((u) => [u, String(u)]), title: "updates of the solver" },
      y: { from: 0, to: 100, ticks: [0, 25, 50, 75, 100].map((v) => [v, String(v)]), text: (v) => `${Math.round(v)} %` },
      lines: REWARDS.map(([kind, name, color]) => ({
        name,
        color,
        points: updates.map((u, i) => {
          const values = shares[measure][kind].map((values) => values[i]);
          return [u, mean(values), Math.min(...values), Math.max(...values)];
        }),
      })),
      flat,
    });
  chart("luckWorked", "worked", "The share of solutions with only correct calculations, during the training");
  chart("luckAnswers", "answers", "The share of correct answers, during the training", [{ name: "guessing", color: "var(--muted)", y: 50 }]);
}
