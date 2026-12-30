/* What every part of the page needs. */
export const $ = (id) => document.getElementById(id);
export const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const minus = (text) => String(text).replace(/(^|[^a-z])-/g, "$1−");
/* A step as the solver has written it, without the marks of LaTeX and Markdown */
export const plain = (step) => minus(step.replace(/\\boxed\{(.*?)\}/, "$1").replace(/\*\*/g, ""));
export const thousands = (n) => Math.round(n).toLocaleString("en-US");
export const make = (tag, name = "", ...inside) => {
  const element = document.createElement(tag);
  if (name) element.className = name;
  element.append(...inside);
  return element;
};
export const load = async (name) => (await fetch(new URL(`data/${name}.json?v=6`, import.meta.url))).json();

const TICK = '<path d="M3.6 8.3l3 3.1 5.9-6.7"/>';
const CROSS = '<path d="M4.4 4.4l7.2 7.2M11.6 4.4l-7.2 7.2"/>';
export function mark(right) {
  const box = make("span", `mark ${right ? "ours" : "other"}`);
  box.innerHTML = `<svg viewBox="0 0 16 16" aria-hidden="true">${right ? TICK : CROSS}</svg>`;
  return box;
}

/* A canvas that is drawn while it can be seen. */
export function onStage(canvas, resize, tick) {
  let last = 0, seen = false, width = 0, height = 0;
  const fit = () => {
    const box = canvas.parentElement.getBoundingClientRect();
    if (Math.abs(box.width - width) < 1 && Math.abs(box.height - height) < 1) return;
    [width, height] = [box.width, box.height];
    resize(width, height, Math.min(devicePixelRatio || 1, 2));
  };
  const loop = (now) => {
    if (!seen) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    fit();
    tick(dt);
    requestAnimationFrame(loop);
  };
  new IntersectionObserver(([entry]) => {
    const before = seen;
    seen = entry.isIntersecting;
    if (seen && !before) {
      last = performance.now();
      requestAnimationFrame(loop);
    }
  }).observe(canvas);
  fit();
}

/* Formulas in the text of the models. KaTeX comes from a CDN; without it the text stays readable as it is. */
export function mathText(element, text) {
  element.textContent = text.replace(/(^|\n)\s*(\\boxed\{[^\n]*\})/g, "$1\\($2\\)");
  const draw = () => window.renderMathInElement?.(element, {
    delimiters: [["\\(", "\\)", false], ["\\[", "\\]", true], ["$$", "$$", true], ["$", "$", false]].map(([left, right, display]) => ({ left, right, display })),
    throwOnError: false,
  });
  if (window.renderMathInElement) draw();
  else $("katex")?.addEventListener("load", draw, { once: true });
}
