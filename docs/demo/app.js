import { compare } from "./compare.js";
import { decision, dials } from "./inside.js";
import { luck } from "./luck.js";
import { load } from "./page.js";
import { solver } from "./solver.js";
import { training } from "./training.js";
import { trees } from "./trees.js";

document.documentElement.classList.add("js");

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

compare(await load("parts"));
decision();
dials();
const [learned, grown, taught, lucky] = await Promise.all(["training", "trees", "solver", "luck"].map(load));
training(learned);
trees(grown);
solver(taught);
luck(lucky);
