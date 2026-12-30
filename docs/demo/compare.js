/* "Before and after the training": one problem, and what each of the three parts of the project changes about it. */
import { $, make, mark, minus, plain, still } from "./page.js";

const SVG = "http://www.w3.org/2000/svg";
const draw = (tag, attributes, ...inside) => {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...inside);
  return element;
};

export function compare(data) {
  const lengths = Object.keys(data);
  let length = lengths[0];
  let at = 0;
  let grow = () => {}; // draws the trees of the problem that is shown

  /* ---- the choice */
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
  $("cmpLength").replaceChildren(...lengths.map((n) => button(`${n} numbers`, `Sums of ${n} numbers`, () => choose(n))));
  const go = (by) => {
    at = (at + by + data[length].problems.length) % data[length].problems.length;
    show();
  };
  $("cmpNext").onclick = () => go(1);
  $("cmpBack").onclick = () => go(-1);

  function choose(n) {
    length = n;
    press($("cmpLength"), lengths.indexOf(n));
    const { problems, all } = data[n];
    $("cmpPick").replaceChildren(...problems.map((_, i) => button(String(i + 1), `Problem ${i + 1}`, () => ((at = i), show()))));
    for (const place of document.querySelectorAll("[data-total]")) {
      const values = Object.values(all[place.dataset.total]);
      [...place.querySelectorAll("p")].forEach((row, i) => {
        row.style.setProperty("--v", values[i]);
        row.querySelector("b").textContent = `${Math.round(values[i])} %`;
      });
    }
    const { steps, passed, right, sums, from_scratch: scratch } = data[n].searched;
    $("cmpWhyPrm").textContent = `in ${data[n].wrong_solutions} solutions with a mistake`;
    $("cmpWhySearch").textContent = `${passed} solutions accepted, ${right} of them correct`;
    $("cmpWhySolver").textContent = `average of ${data[n].trainings} training runs`;
    const words = passed - sums > passed / 2 ? ` Of the ${passed} accepted solutions, ${passed - sums} contain no sum at all, only words in which the reward model finds no mistake.` : "";
    $("cmpFine").textContent = `The ${problems.length} problems are neighbours in the test set, chosen where their results are closest to those of all 300. In the tree search and in the post-training, a calculator helps the reward model. The tree search writes ${Math.round(steps)} steps per problem on average, and if no solution is accepted, the first answer is kept.${words} If the solver starts from the beginning after every mistake instead of going back, it solves ${Math.round(scratch)}\u00a0%. The bars for the fine-tuning were measured on sampled solutions to 300 other problems.`;
    at = data[n].first;
    show();
  }

  /* ---- a search as a picture. Every step: [its parent, "is-right", "is-wrong" or "is-off", the words]. The steps of `path` lead to the answer. */
  function tree(place, { steps, path, right }, rows) {
    const width = place.clientWidth || 190; // one to one, so that its steps stand at the height of the lines beside it
    const row = parseFloat(getComputedStyle($("cmp")).getPropertyValue("--row"));
    const below = steps.map(() => []);
    const first = [];
    steps.forEach(([parent], i) => (parent < 0 ? first : below[parent]).push(i));
    const [x, y] = [[], []];
    let ends = 0;
    const put = (i, depth) => {
      y[i] = depth;
      below[i].forEach((k) => put(k, depth + 1));
      x[i] = below[i].length ? (x[below[i][0]] + x[below[i].at(-1)]) / 2 : ends++;
    };
    first.forEach((i) => put(i, 0));
    const gap = Math.min(26, (width - 16) / Math.max(1, ends - 1));
    const X = (i) => width / 2 + (i < 0 ? 0 : (x[i] - (ends - 1) / 2) * gap);
    const Y = (i) => (i < 0 ? -0.14 * row : (y[i] + 0.5) * row);
    const size = Math.max(2.2, Math.min(4.6, gap * 0.4));
    const [lines, dots] = [draw("g", { fill: "none" }), draw("g", {})];
    const chosen = new Set(path);
    steps.forEach(([parent, verdict, words], i) => {
      const [x0, y0, x1, y1] = [X(parent), Y(parent), X(i), Y(i)];
      const look = `${verdict}${chosen.has(i) ? " is-path" : ""}`;
      const late = `--late:${still ? 0 : ((i / steps.length) * 1.2).toFixed(2)}s`;
      lines.append(draw("path", { class: look, style: late, d: `M${x0} ${y0}C${x0} ${y0 + (y1 - y0) * 0.6} ${x1} ${y1 - (y1 - y0) * 0.6} ${x1} ${y1}` }));
      const dot = draw("g", { class: look, style: late, transform: `translate(${x1.toFixed(1)} ${y1})` }, draw("circle", { r: Math.max(row / 2, 9), class: "touch" }));
      if (i === path.at(-1)) {
        dot.append(draw("circle", { r: 8, class: right ? "end" : "end is-bad" }));
        dot.append(draw("path", { class: "sign", d: right ? "M-3.6 .2l2.5 2.7 4.7-5.4" : "M-2.8-2.8l5.6 5.6M2.8-2.8l-5.6 5.6" }));
      } else dot.append(draw("circle", { r: size }));
      dot.dataset.words = plain(words) + { "is-right": "", "is-wrong": ": wrong", "is-off": "" }[verdict];
      dots.append(dot);
    });
    dots.append(draw("circle", { cx: width / 2, cy: Y(-1), r: 4, class: "root" }));
    const svg = draw("svg", { viewBox: `0 ${-0.4 * row} ${width} ${(rows + 0.4) * row}`, role: "img", "aria-label": `${steps.length} steps` }, lines, dots);
    svg.style.marginTop = `${-0.4 * row}px`;
    place.replaceChildren(svg);
    svg.onpointermove = svg.onpointerdown = ({ target }) => read(target.closest("[data-words]"));
    svg.onpointerleave = () => read();
  }
  const read = (dot) => {
    const tip = $("cmpTip");
    tip.hidden = !dot;
    if (!dot) return;
    tip.textContent = dot.dataset.words;
    const [spot, frame] = [dot.getBoundingClientRect(), tip.parentElement.getBoundingClientRect()];
    const half = tip.offsetWidth / 2;
    tip.style.left = `${Math.max(half, Math.min(frame.width - half, spot.x + spot.width / 2 - frame.x))}px`;
    tip.style.top = `${spot.y - frame.y - 4}px`;
  };

  /* ---- a solution, line by line. What follows the first mistake is dim. */
  const late = (element, i) => {
    element.style.setProperty("--late", `${still ? 0 : (0.07 * i).toFixed(2)}s`);
    return element;
  };
  const solution = (place, { steps, wrong }) =>
    place.replaceChildren(...steps.map((words, i) => {
      const judged = wrong < 0 || i <= wrong;
      return late(make("li", judged ? "" : "is-off", judged ? mark(i !== wrong) : make("i"), make("span", "", plain(words))), i);
    }));
  const says = (place, good, words) => {
    place.className = `cmp__says ${good ? "ours" : "other"}`;
    place.replaceChildren(mark(good), make("span", "", words));
  };
  const depth = (steps) => {
    const deep = [];
    steps.forEach(([parent], i) => (deep[i] = parent < 0 ? 1 : deep[parent] + 1));
    return Math.max(1, ...deep);
  };

  function show() {
    const { problem, answer, before, after, said, search } = data[length].problems[at];
    press($("cmpPick"), at);
    $("cmpProblem").textContent = minus(problem);
    $("cmpAnswer").textContent = minus(answer);
    const rows = Math.max(before.steps.length, after.steps.length, depth(search.steps));
    $("cmp").style.setProperty("--rows", rows);

    // 1. the reward model: one solution, judged twice
    $("cmpMarks").replaceChildren(...before.steps.map((words, i) => {
      const cells = ["before", "after"].map((when) => {
        const found = said[when];
        return make("span", "cmp__mark", ...(found === null || (found >= 0 && i > found) ? [] : [mark(i !== found)]));
      });
      return late(make("li", i === before.wrong ? "is-truth" : "", make("span", "", plain(words)), ...cells), i);
    }));
    for (const when of ["before", "after"]) {
      says($(`cmpMarks_${when}`), said[when] === before.wrong, said[when] === null ? "no verdict" : said[when] < 0 ? "none" : `line ${said[when] + 1}`);
    }

    // 2. the solver in one go, and the search
    const alone = before.steps.map((words, i) => [i - 1, before.wrong < 0 || i < before.wrong ? "is-right" : i > before.wrong ? "is-off" : "is-wrong", words]);
    grow = () => {
      tree($("cmpAlone"), { steps: alone, path: alone.map((_, i) => i), right: before.right }, rows);
      tree($("cmpTree"), { ...search, steps: search.steps.map(([parent, good, words]) => [parent, good ? "is-right" : "is-wrong", words]) }, rows);
    };
    grow();
    says($("cmpAloneSays"), !!before.right, before.right ? "solved" : "wrong answer");
    says($("cmpTreeSays"), !!search.right, !search.path.length ? "first answer kept" : search.right ? "solved" : "wrong answer");

    // 3. the solver
    for (const [place, one] of [["cmpBefore", before], ["cmpAfter", after]]) {
      solution($(place), one);
      says($(`${place}Says`), !!one.right, one.right ? "solved" : "wrong answer");
    }
    read();
    $("cmp").classList.remove("is-new");
    void $("cmp").offsetWidth; // the parts run in again
    $("cmp").classList.add("is-new");
  }

  choose(length);
  let wide = innerWidth;
  addEventListener("resize", () => {
    if (wide === (wide = innerWidth)) return; // on a phone, the bar of the browser comes and goes
    $("cmp").classList.remove("is-new");
    grow();
  });
}
