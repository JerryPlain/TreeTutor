"""Take the film of the demo page (docs/demo/film.js) frame by frame: the animated WebP of the README and a still.

Needs a Chromium: ``playwright install chromium``, or name one in the environment variable CHROMIUM.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import functools
import http.server
import io
import os
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PAGE = """<!doctype html><style>
@font-face { font-family: "Source Serif 4"; src: url(/scripts/figures/fonts/SourceSerif4-Regular.ttf); font-weight: 400 }
@font-face { font-family: "Source Serif 4"; src: url(/scripts/figures/fonts/SourceSerif4-Semibold.ttf); font-weight: 600 }
</style><canvas id="c"></canvas><script type="module">
import { Film } from "/docs/demo/film.js";
await Promise.all([400, 600].map((w) => document.fonts.load(`${w} 20px "Source Serif 4"`)));
const canvas = document.getElementById("c");
const film = new Film(canvas);
film.resize(1280, 720, SCALE);
let ticks = 0;
window.at = (tick) => { // sixtieths of a second from the start; null once the film is over
  for (; ticks < tick && !film.runs; ticks++) film.advance(1 / 60);
  if (film.runs) return null;
  film.draw();
  return canvas.toDataURL("image/png").split(",")[1];
};
</script>"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


def take(ticks: list[int], scale: float) -> list[bytes]:
    """The frames at these moments, as PNG; those past the end are left out."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page_text = PAGE.replace("SCALE", str(scale))
    taken = []
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page()
        page.on("pageerror", lambda error: print("page error:", error))
        page.route("**/film", lambda route: route.fulfill(body=page_text, content_type="text/html"))
        page.goto(f"http://127.0.0.1:{server.server_port}/film")
        page.wait_for_function("window.at")
        for tick in ticks:
            if (data := page.evaluate(f"window.at({tick})")) is None:
                break
            taken.append(base64.b64decode(data))
        browser.close()
    server.shutdown()
    return taken


def film(fps: int, scale: float, workers: int) -> list[Image.Image]:
    """Every worker films its own stretch: the clock is the film's own, so the pieces fit together."""
    ticks = [60 * i // fps for i in range(1, 60 * fps)]
    size = 4 * fps
    pieces = [ticks[i : i + size] for i in range(0, len(ticks), size)]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        taken = [frame for piece in pool.map(take, pieces, [scale] * len(pieces)) for frame in piece]
    return [Image.open(io.BytesIO(frame)).convert("RGB") for frame in taken]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--quality", type=int, default=45)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    parser.add_argument("--stills", type=float, nargs="+", help="only write the frames at these seconds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stills:
        seconds = sorted(args.stills)
        for second, frame in zip(seconds, take([round(60 * second) for second in seconds], args.scale)):
            (args.out / f"film_{second:g}s.png").write_bytes(frame)
        return
    taken = film(args.fps, args.scale, args.workers)
    taken[-2 * args.fps].save(args.out / "film.png", optimize=True)  # the last scene, as a still
    file = args.out / "film.webp"
    taken[0].save(file, save_all=True, append_images=taken[1:], duration=round(1000 / args.fps), loop=0,
                  quality=args.quality, method=3)  # fmt: skip
    print(file, len(taken) / args.fps, "s", round(file.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
