/* From steps to examples to a trained model: the counts, one example after the other, and the learning curve. */
import { $, make, minus, thousands } from "./page.js";

export function training(data) {
  const { labels } = data;
  const labelled = labels["(steps) labelled correct"] + labels["(steps) labelled incorrect"];
  const numbers = { tProblems: data.problems, tSteps: data.steps, tLabelled: labelled, tExamples: data.examples_total };
  for (const [id, n] of Object.entries(numbers)) $(id).textContent = thousands(n);

  // ---- one example as the model sees it
  let at = 0;
  const show = () => {
    const { question, answer } = data.examples[at % data.examples.length];
    $("exampleQuestion").textContent = minus(question);
    const [reason, verdict] = answer.split("\n\n");
    $("exampleAnswer").replaceChildren(`${minus(reason)}\n`, make("b", verdict.includes("incorrect") ? "other" : "ours", verdict));
  };
  $("exampleNext").onclick = () => {
    at += 1;
    show();
  };
  show();

  // ---- the learning curve
  const { loss, examples_total: total } = data;
  const [width, height, left, right, top, low] = [560, 300, 40, 552, 14, 262];
  const most = Math.ceil(Math.max(...loss) * 5) / 5;
  const x = (i) => left + ((right - left) * i) / (loss.length - 1);
  const y = (v) => low - ((low - top) * v) / most;
  const seen = (i) => Math.round((((i + 1) / loss.length) * data.epochs * total) / 50) * 50;
  const line = loss.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  const ticks = [0, most / 2, most];
  $("curve").setAttribute("viewBox", `0 0 ${width} ${height}`);
  $("curve").innerHTML = `
    ${ticks.map((v) => `<path class="grid" d="M${left} ${y(v)}H${right}"/><text x="${left - 9}" y="${y(v) + 5}" text-anchor="end">${v ? v.toFixed(1) : 0}</text>`).join("")}
    <text x="${left}" y="${height - 12}">0</text><text x="${right}" y="${height - 12}" text-anchor="end">${thousands(seen(loss.length - 1))} examples seen</text>
    <path class="line" d="${line}"/><g class="at" hidden><path d="M0 ${top}V${low}"/><circle r="5"/></g>`;
  const cursor = $("curve").querySelector(".at");
  $("curve").onpointermove = ({ clientX }) => {
    const box = $("curve").getBoundingClientRect();
    const i = Math.round(((((clientX - box.left) / box.width) * width - left) / (right - left)) * (loss.length - 1));
    if (i < 0 || i >= loss.length) return;
    cursor.removeAttribute("hidden");
    cursor.setAttribute("transform", `translate(${x(i)} 0)`);
    cursor.querySelector("circle").setAttribute("cy", y(loss[i]));
    $("curveAt").textContent = `after ${thousands(seen(i))} examples: loss ${loss[i].toFixed(3)}`;
  };
  $("curve").onpointerleave = () => {
    cursor.setAttribute("hidden", "");
    $("curveAt").textContent = "";
  };
}
