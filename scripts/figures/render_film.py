"""Take the film of the demo page (docs/demo/film.js) frame by frame: the animated WebP of the README and a still.

With ``--mp4 clip.mp4 --size 1280x800`` it becomes a video instead, which needs ffmpeg. ``--clip`` takes the film without
a sentence (clip.js), for places where it is shown small.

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
import subprocess
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PAGE = """<!doctype html><style>
@font-face { font-family: "Source Serif 4"; src: url(/scripts/figures/fonts/SourceSerif4-Regular.ttf); font-weight: 400 }
@font-face { font-family: "Source Serif 4"; src: url(/scripts/figures/fonts/SourceSerif4-Semibold.ttf); font-weight: 600 }
</style><canvas id="c"></canvas><script type="module">
import { FILM as Film } from "SOURCE";
await Promise.all([400, 600].map((w) => document.fonts.load(`${w} 20px "Source Serif 4"`)));
const read = async (name) => (await fetch(`/docs/demo/data/${name}.json`)).json();
const canvas = document.getElementById("c");
const film = new Film(canvas, { judgements: await read("judgements"), training: await read("training") });
film.resize(WIDTH, HEIGHT, SCALE);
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


def take(ticks: list[int], size: tuple[int, int], scale: float, clip: bool) -> list[bytes]:
    """The frames at these moments, as PNG; those past the end are left out."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page_text = PAGE.replace("FILM", "Clip" if clip else "Film")
    page_text = page_text.replace("SOURCE", "/scripts/figures/clip.js" if clip else "/docs/demo/film.js")
    for name, value in {"WIDTH": size[0], "HEIGHT": size[1], "SCALE": scale}.items():
        page_text = page_text.replace(name, str(value))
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


def film(fps: int, size: tuple[int, int], scale: float, clip: bool, workers: int) -> list[bytes]:
    """Every worker films its own stretch: the clock is the film's own, so the pieces fit together."""
    ticks = [60 * i // fps for i in range(1, 60 * fps)]
    long = 3 * fps
    pieces = [ticks[i : i + long] for i in range(0, len(ticks), long)]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        taken = pool.map(take, pieces, *([value] * len(pieces) for value in (size, scale, clip)))
        return [frame for piece in taken for frame in piece]


def write_mp4(frames: list[bytes], fps: int, file: Path, quality: int) -> None:
    command = [os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "png"]
    command += ["-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(quality)]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(file)]
    subprocess.run(command, input=b"".join(frames), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="store_true", help="the film without a sentence")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--size", default="1280x720", help="of the picture before scaling")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--quality", type=int, default=45)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    parser.add_argument("--mp4", type=Path, help="write a video to this file; --quality is then the CRF")
    parser.add_argument("--stills", type=float, nargs="+", help="only write the frames at these seconds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    size = tuple(int(n) for n in args.size.split("x"))
    if args.stills:
        seconds = sorted(args.stills)
        for second, frame in zip(
            seconds, take([round(60 * second) for second in seconds], size, args.scale, args.clip)
        ):
            (args.out / f"film_{second:g}s.png").write_bytes(frame)
        return
    frames = film(args.fps, size, args.scale, args.clip, args.workers)
    if args.mp4:
        write_mp4(frames, args.fps, args.mp4, args.quality)
        print(args.mp4, len(frames) / args.fps, "s", round(args.mp4.stat().st_size / 1e6, 1), "MB")
        return
    taken = [Image.open(io.BytesIO(frame)).convert("RGB") for frame in frames]
    taken[-2 * args.fps].save(args.out / "film.png", optimize=True)  # the last scene, as a still
    file = args.out / "film.webp"
    taken[0].save(file, save_all=True, append_images=taken[1:], duration=round(1000 / args.fps), loop=0,
                  quality=args.quality, method=3)  # fmt: skip
    print(file, len(taken) / args.fps, "s", round(file.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
