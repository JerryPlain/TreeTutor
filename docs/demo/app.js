import { CHAPTERS, Film } from "./film.js";
import { COLOURS } from "./forest.js";
import { decision, dials } from "./inside.js";
import { judge } from "./judge.js";
import { $, load, make, minus, onStage, still } from "./page.js";
import { training } from "./training.js";
import { trees } from "./trees.js";

document.documentElement.classList.add("js");

/* ---- the film */
function film(data) {
  const show = new Film($("film"), data, ({ title, line, chapter }) => {
    $("filmTitle").textContent = title;
    $("filmLine").replaceChildren(...line.map(([text, colour]) => {
      const part = make("span", "", minus(text));
      if (colour !== COLOURS.grey) part.style.color = `rgb(${colour.join(" ")})`;
      return part;
    }));
    [...$("filmChapters").children].forEach((li, i) => li.firstChild.setAttribute("aria-current", i === chapter));
  });
  let playing = !still;
  const button = () => {
    $("filmPlay").textContent = playing ? "Pause" : "Play";
    $("filmPlay").setAttribute("aria-pressed", playing);
  };
  $("filmPlay").onclick = () => {
    playing = !playing;
    button();
  };
  $("filmChapters").replaceChildren(...CHAPTERS.map((name, i) => {
    const go = make("button", "", name);
    go.type = "button";
    go.onclick = () => {
      show.jump(i);
      playing = true;
      button();
    };
    return make("li", "", go);
  }));
  button();
  onStage($("film"), (w, h, ratio) => show.resize(w, h, ratio), (dt) => {
    if (playing) show.advance(dt);
    show.draw();
  });
  if (still) {
    show.jump(CHAPTERS.length - 1);
    for (let i = 0; i < 60 * 8; i++) show.advance(1 / 60);
  }
  return show;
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

decision();
dials();
const [judgements, learned, grown] = await Promise.all(["judgements", "training", "trees"].map(load));
window.verdicttree = { film: film({ judgements, training: learned }) };
for (const when of document.querySelectorAll("[data-score]")) {
  when.textContent = judgements.solutions.filter((s) => s[when.dataset.score].found === s.truth).length;
}
judge(judgements);
training(learned);
trees(grown);
