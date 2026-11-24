"""Gradio demo of ViDiHand2: upload or pick a video, give or estimate its camera, get the MANO and joint overlays and a
result zip. Run from the repository root: python demo_gradio/app.py [--port 7860] [--resize 480 | none]"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gradio as gr
from gradio.utils import get_upload_folder
import imageio_ffmpeg
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.camera import estimate_camera, load_estimator
from utils.io import even_pad, load_camera, load_sample, load_video, model_size, resize, save_camera, save_npz, save_video
from utils.visualizer import Visualizer
from vidihand_v2.inference import load_model

OUTPUTS = Path(__file__).resolve().parent / "outputs"  # per-request result folders and the example previews
# H2O, then the in-the-wild cases of the project page
NAMES = dict(h2o="H2O", plant="Plant", basin="Basin", car="Car", bakery="Bakery", mower="Lawn Mower", shelf="Shelf")
SAMPLES = [(str(ROOT / "datasets" / "sample" / f"{name}.mp4"), str(ROOT / "datasets" / "sample" / f"{name}_camera.json")) for name in NAMES]
model = visualizer = None
GPU = threading.Lock()
REVISION = {}  # session -> input revision; a run started for an older revision stops at its next step
KEEP = 6 * 3600  # seconds result folders are kept
MAX_FRAMES, MAX_SIDE, MAX_ASPECT = 3000, 2560, 4.0  # input limits: frames, pixels on the long side, long / short side
RESIZE = 480  # --resize: the model's short side in pixels, or None for the input size (see ViDiHand2.__call__); the results are always
#   in the input video and camera


def preview(video):
    """A small 6-second preview of an example video for the gallery, and its first frame as the poster of the tile (made once).
    The tiles show the poster and load their video only on hover: with every tile preloading its video, browsers stop after a
    few media loads per page and the last tiles stay blank."""
    path = OUTPUTS / "previews" / f"{Path(video).stem}_320.mp4"
    poster = path.with_suffix(".jpg")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", video, "-t", "6", "-vf", "scale=320:-2",
                        "-an", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True)
    if not poster.is_file():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(path), "-frames:v", "1", "-q:v", "3",
                        str(poster)], check=True)
    return str(path)


def save_render(path, draw, prediction, sample, done):
    """Renders a prediction over the video in 30-frame chunks into an mp4, counting rendered frames in done[0]."""
    video, K = sample["video"], sample["K"]

    def frames():
        for start in range(0, len(video), 30):
            part = {key: value[start:start + 30] for key, value in prediction.items()}
            yield from draw(part, video[start:start + 30], K[start:start + 30])
            done[0] += len(video[start:start + 30])

    save_video(path, frames(), sample["fps"])


def show_time_left():
    """Adds the remaining time to the progress text of the tqdm bars gradio tracks."""
    update = getattr(tqdm, "__update__orig__", None)
    if update is None:
        return

    def update_with_time(bar, n=1):
        if getattr(bar, "disable", False):  # a disabled bar (TQDM_DISABLE=1) has no text to extend
            return update(bar, n)
        for tracked in getattr(getattr(bar, "_progress", None), "iterables", []):
            if tracked._tqdm is bar:
                done, total, elapsed = bar.n + n, bar.total, bar.format_dict["elapsed"]
                left = f" · {tqdm.format_interval(elapsed / done * (total - done))} left" if done and total else ""
                tracked.desc = f"{bar.desc.rstrip(': ')}{left}"
        return update(bar, n)

    tqdm.__update__orig__ = update_with_time


def expire():
    """Deletes result folders older than KEEP."""
    OUTPUTS.mkdir(exist_ok=True)
    for old in OUTPUTS.iterdir():
        if old.is_dir() and old.name != "previews" and time.time() - old.stat().st_mtime > KEEP:
            shutil.rmtree(old, ignore_errors=True)


def run(video, source, camera_file, trim, ticket, request: gr.Request, progress=gr.Progress(track_tqdm=True)):
    """The /run endpoint: checks the inputs, then streams the reconstruction (`progress` makes gradio track the tqdm bars)."""
    stale = lambda: ticket is not None and REVISION.get(request.session_hash, 0) != ticket
    if stale():
        return
    if video is None:
        raise gr.Error("Add a video first: upload one, or pick one of the Examples at the bottom.")
    if source == "upload" and camera_file is None:
        raise gr.Error("Upload a camera JSON, or choose “Estimate (Depth Anything 3)”.")
    torch.cuda.reset_peak_memory_stats()
    expire()
    reader = imageio_ffmpeg.read_frames(video)
    try:
        meta = next(reader)
    except OSError:
        raise gr.Error("The video could not be read: upload a video file that holds a video stream.")
    reader.close()
    fps, expected, estimate = meta["fps"], max(1, round(meta["duration"] * meta["fps"])), source != "upload"
    if max(meta["size"]) > MAX_ASPECT * min(meta["size"]):
        raise gr.Error(f"The demo takes videos of up to {MAX_ASPECT:g}:1, this one is {meta['size'][0]}x{meta['size'][1]}: crop it first.")
    if expected > MAX_FRAMES or max(meta["size"]) > MAX_SIDE:
        raise gr.Error(f"The demo takes videos of up to {MAX_FRAMES} frames and {MAX_SIDE} pixels on the long side, this one has "
                       f"{expected} frames of {meta['size'][0]}x{meta['size'][1]}: trim or downscale it first.")
    if estimate and not fps > 0:
        raise gr.Error("The video's frame rate could not be read: upload a camera JSON (it carries the fps) instead of estimating the camera.")
    name = clip_name(video, trim)
    out = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=OUTPUTS))
    try:
        yield from reconstruct(video, camera_file, ticket, request, name, out, fps, expected, estimate)
    finally:
        if not any(out.glob("*.zip")):
            shutil.rmtree(out, ignore_errors=True)
        expire()


def reconstruct(video, camera_file, ticket, request, name, out, fps, expected, estimate):
    """Loads the video and its camera, runs the model, renders both overlays and writes the zip; yields the two videos and the zip."""
    wait, padded = (gr.skip(),) * 3, None
    stale = lambda: ticket is not None and REVISION.get(request.session_hash, 0) != ticket
    desc = "Loading the video and estimating the camera" if estimate else "Loading the video"
    with tqdm(total=expected * (3 if estimate else 1), desc=desc, unit="frame") as bar:
        frames = load_video(video, bar)
        if len(frames) > MAX_FRAMES:
            raise gr.Error(f"The demo takes videos of up to {MAX_FRAMES} frames, this one has {len(frames)}: trim it first.")
        bar.total = len(frames) * (3 if estimate else 1)
        yield wait
        if stale():
            return
        if not estimate:
            decoded = frames.shape[1:3]
            frames = read_camera(camera_file, frames, fps, out)
            padded = decoded if frames.shape[1:3] != decoded else None  # the decoder padded an odd size; the zip's video keeps it
        else:
            with GPU, ThreadPoolExecutor(1) as pool:
                if stale():
                    return
                save_camera(out / "camera.json", pool.submit(estimate_camera, frames, fps).result())
        bar.update(bar.total - bar.n)
    try:
        sample = load_sample(frames, out / "camera.json", name=name)
    except (KeyError, ValueError) as error:
        raise gr.Error(f"The camera JSON does not fit this video. {error}")
    # the frames go to the model on its canvas (it would resize them the same way; resized here, fewer bytes travel), intrinsics mapped
    # with them; the overlays and outputs use the input video and camera
    canvas = model_size(sample["video"].shape[2], sample["video"].shape[1], RESIZE)
    model_input = dict(sample, **dict(zip(("video", "K"), resize(sample["video"], sample["K"], canvas))))
    yield wait
    if stale():
        return
    with GPU:
        if stale():
            return
        try:
            prediction = model(model_input, resize=RESIZE)
        except ValueError as error:
            raise gr.Error(str(error))
    yield wait
    if stale():
        return
    n = len(sample["video"])
    with tqdm(total=2 * n + max(1, n // 5), desc="Rendering MANO and joints", unit="frame") as bar:
        with GPU, ThreadPoolExecutor(2) as pool:
            if stale():
                return
            counts = [[0], [0]]
            jobs = [pool.submit(save_render, out / f"{name}.mp4", draw, prediction[name], sample, done)
                    for (name, draw), done in zip((("mano", visualizer.render_mano), ("joint", visualizer.render_joints)), counts)]
            while not all(job.done() for job in jobs):
                time.sleep(0.2)
                bar.update(counts[0][0] + counts[1][0] - bar.n)
            for job in jobs:
                job.result()
            bar.update(counts[0][0] + counts[1][0] - bar.n)
        yield wait
        if stale():
            return
        archive = out / f"{sample['name']}_vidihand_v2.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.write(video, f"input_video{Path(video).suffix}")
            if padded:  # the zip's camera JSON describes its video (padding on the right / bottom: the intrinsics stay)
                save_camera(out / "camera_zip.json", dict(load_camera(out / "camera.json"), size=(padded[1], padded[0])))
            zf.write(out / ("camera_zip.json" if padded else "camera.json"), "camera.json")
            for name in ("mano", "joint"):
                save_npz(out / f"{name}.npz", prediction[name])
                zf.write(out / f"{name}.mp4", f"{name}.mp4")
                zf.write(out / f"{name}.npz", f"{name}.npz")
        bar.update(bar.total - bar.n)
    print(f"{out.name}: {n} frames, peak GPU of the app {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)
    yield str(out / "mano.mp4"), str(out / "joint.mp4"), gr.DownloadButton(value=str(archive), interactive=True, variant="primary")


def trim_changed(trim):
    """Warns about a failed cut and deselects the example after a successful one."""
    if trim == "failed":
        gr.Warning("The video could not be cut. Trim it again.")
    return gr.Gallery(selected_index=None) if trim and trim != "failed" else gr.skip()


def cut_video(payload):
    """Cuts the uploaded video to the requested time range (ffmpeg); returns the updates of (video, trim info): (the cut video, no
    change) or (no change, "failed")."""
    request = json.loads(payload)
    source, start, end = uploaded(request["path"]), float(request["start"]), float(request["end"])
    reader = imageio_ffmpeg.read_frames(str(source))
    meta = next(reader)
    reader.close()
    out = Path(tempfile.mkdtemp(prefix="trim_", dir=OUTPUTS)) / f"{source.stem}.mp4"
    done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(source),
                           "-t", f"{end - start:.3f}", "-map", "0:v:0", "-map", "0:a?", *even_pad(*meta["size"]), "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(out)],
                          capture_output=True, text=True)
    if done.returncode or not out.is_file():
        print(f"cutting {source} to {start:.3f}-{end:.3f} s failed: {done.stderr.strip()[-500:]}", flush=True)
        return gr.skip(), "failed"
    return str(out), gr.skip()


def clip_name(video, trim):
    """The result name: the video's name, with the trim range when it was cut."""
    if not trim or trim == "failed":
        return Path(video).stem
    cut = json.loads(trim)
    return f"{Path(str(cut['name'])).name}_trim_{float(cut['start']):.1f}-{float(cut['end']):.1f}s"


def uploaded(path):
    """The path of a file in gradio's upload folder (refuses any other path)."""
    path = Path(path).resolve()
    if not path.is_relative_to(Path(get_upload_folder()).resolve()) or not path.is_file():
        raise gr.Error("The original video is no longer available. Load it again.")
    return path


def restore_video(payload):
    """The original upload of a cut video."""
    return str(uploaded(json.loads(payload)["path"]))


def read_camera(camera_file, frames, fps, out):
    """Checks an uploaded camera JSON against the video and writes it as out/camera.json (one row per frame); returns the frames
    (cropped by one pixel when the JSON has an odd size the decoder padded)."""
    try:
        camera = load_camera(camera_file)
    except (KeyError, TypeError, ValueError) as error:
        raise gr.Error(f"Could not read the camera JSON. {error}")
    width, height = camera["size"]
    if (width % 2 or height % 2) and frames.shape[1:3] == (height + height % 2, width + width % 2):
        frames = np.ascontiguousarray(frames[:, :height, :width])
    if fps > 0 and abs(camera["fps"] - fps) > 0.01 * fps:
        raise gr.Error(f"The camera JSON says {camera['fps']:g} fps but the video runs at {fps:g} fps.")
    if len(camera["K"]) == len(frames):
        shutil.copy(camera_file, out / "camera.json")
    elif not np.allclose(camera["K"], camera["K"][:1], rtol=0.0, atol=1e-6):
        raise gr.Error(f"The camera JSON's intrinsics change per frame, so it needs one row per frame: it has {len(camera['K'])} rows "
                       f"for {len(frames)} frames (a trimmed video needs the rows of its frames).")
    else:  # one fixed camera for a video of another length (a trimmed video): its first row for every frame
        n = len(frames)
        save_camera(out / "camera.json", dict(camera, K=np.repeat(camera["K"][:1], n, 0), E=np.full((n, 4, 4), np.nan),
                                              source_frame_ids=np.arange(n)))
    return frames


CSS = """
.gradio-container {max-width: 1600px !important; margin: auto}
footer {display: none !important}
.progress-text:not([data-queue]) {display: none !important}
.progress-text[data-queue] {font-size: 0 !important}
.progress-text[data-queue]::after {content: "Waiting in the queue · " attr(data-queue); font-size: 0.9rem}
#input-video:not([data-cut]) button[aria-label="Reset video to initial value"] {display: none !important}
#input-video:has(.edit-buttons) {height: auto !important}
#trim-info, #trim-request, #restore-video {display: none !important}
#hero h1 {font-size: 2rem; font-weight: 800; margin: 0}
.step h3 {font-size: 1.4rem; font-weight: 700; margin: 0.3rem 0 0}
.guide h3 {margin: 0 0 6px}
.guide ul {margin: 0; padding-left: 1.2em}
.guide li {margin: 4px 0}
#camera-hint, #camera-file {height: 64px !important; min-height: 64px !important; max-height: 64px !important; box-sizing: border-box}
#camera-hint {display: flex; align-items: center; padding: 0 !important; color: var(--body-text-color-subdued); font-size: 0.9rem}
#camera-file button {height: 100% !important}
#camera-file .wrap {flex-direction: row; align-items: center; gap: 6px; font-size: 0.9rem; line-height: 1}
#camera-file .icon-wrap {width: 18px; height: 18px; margin: 0}
#camera-file .or {margin: 0 2px}
#camera-file .file-preview-holder {height: 100%; display: flex; align-items: center}
#camera-file .file-preview {width: 100%}
#camera .wrap {display: grid; grid-template-columns: 1fr 1fr; gap: 10px}
#camera label {justify-content: center; padding: 14px 10px !important; font-size: 1rem; font-weight: 600; cursor: pointer;
               border: 2px solid var(--border-color-primary); border-radius: 12px}
#camera label.selected {border-color: var(--color-accent); background: var(--color-accent-soft)}
#examples .grid-container {grid-template-columns: repeat(7, minmax(0, 1fr)) !important; gap: 6px}
#examples .caption-label {font-size: 0.72rem; max-width: 100%}
#examples .thumbnail-item > svg {display: none}
#examples .thumbnail-item video {width: 100%; height: 100%; object-fit: cover}
#examples .grid-wrap {height: auto !important; min-height: 0 !important; max-height: none !important; overflow: hidden !important}
"""
JS = r"""() => {
  const start = () => {
    const [a, b] = ["#mano-video video", "#joint-video video"].map((s) => document.querySelector(s));
    if (!a || !b || !a.src || !b.src || a.dataset.started === a.src + b.src) return;
    a.dataset.started = a.src + b.src;
    const ready = (v) => v.readyState >= 3 ? Promise.resolve() : new Promise((r) => v.addEventListener("canplay", r, {once: true}));
    Promise.all([ready(a), ready(b)]).then(() => { for (const v of [a, b]) { v.muted = true; v.currentTime = 0; v.play(); } });
  };
  new MutationObserver(start).observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ["src"]});
  const still = () => document.querySelectorAll("#examples video:not([data-still])").forEach((v) => {
    // the poster (first frame) of the tile comes from the previews folder: the gallery plays gradio's cached copy of the video
    v.dataset.still = "1"; v.muted = true; v.preload = "none";
    v.poster = `${location.origin}/gradio_api/file=__PREVIEWS__/${v.src.split("/").pop().split("?")[0].replace(/\.mp4$/, ".jpg")}`;
  });
  new MutationObserver(still).observe(document.body, {childList: true, subtree: true});
  still();
  const queue = () => document.querySelectorAll(".progress-text").forEach((e) => {
    const m = e.textContent.match(/queue:\s*([\d/]+)/);
    if (m) e.dataset.queue = m[1]; else delete e.dataset.queue;
  });
  new MutationObserver(queue).observe(document.body, {childList: true, subtree: true, characterData: true});
  const clip = (e) => e.target.closest?.("#examples .thumbnail-item")?.querySelector("video");
  document.addEventListener("mouseover", (e) => { const v = clip(e); if (v) { v.muted = true; v.loop = true; v.play(); } });
  document.addEventListener("mouseout", (e) => {
    const v = clip(e);
    if (v && !e.target.closest(".thumbnail-item").contains(e.relatedTarget)) { v.pause(); v.currentTime = 0; }
  });
  const block = () => document.querySelector("#input-video");
  const input = () => block().querySelector("video");
  const post = (id, text) => {
    const field = document.querySelector(`#${id} textarea`);
    if (field.value !== text) { field.value = text; field.dispatchEvent(new Event("input", {bubbles: true})); }
  };
  const filePath = (v) => decodeURIComponent(v.src.split("file=").pop().split("?")[0]);
  const stem = (path) => path.split("/").pop().replace(/\.[^.]+$/, "");
  const iconButton = (label) => block().querySelector(`button[aria-label="${label}"]`);
  const textButton = (text) => [...block().querySelectorAll(".edit-buttons button")].find((b) => b.textContent.trim() === text);
  const handle = (side) => block().querySelector(`button.handle.${side}`);
  const drag = (side, seconds) => {
    const rect = handle(side).parentElement.getBoundingClientRect();
    const x = rect.left + rect.width * Math.min(1, seconds / input().duration);
    handle(side).dispatchEvent(new MouseEvent("mousedown", {bubbles: true, clientX: x}));
    window.dispatchEvent(new MouseEvent("mousemove", {clientX: x, buttons: 1}));
    window.dispatchEvent(new MouseEvent("mouseup"));
  };
  let lastSrc = null, origin = null, home = null, cut = null, plan = null, pending = null, frozen = null;
  const cutShowing = () => origin !== null && input()?.src !== origin.src;
  const thaw = () => { if (frozen) { clearTimeout(frozen.timer); frozen.canvas.remove(); frozen = null; } };
  const freeze = (v) => {
    if (frozen || !v.videoWidth) return;
    const canvas = Object.assign(document.createElement("canvas"), {width: v.videoWidth, height: v.videoHeight});
    canvas.getContext("2d").drawImage(v, 0, 0);
    canvas.style.cssText = "position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none";
    v.closest(".mirror-wrap").append(canvas);
    frozen = {canvas, timer: setTimeout(thaw, 10000)};
  };
  const abandon = () => {
    if (pending) { clearTimeout(pending.timer); pending.done = true; }
    pending = plan = null;
    thaw();
  };
  const restore = () => post("restore-video", JSON.stringify({path: origin.path, nonce: Date.now()}));
  document.addEventListener("change", (e) => { if (e.target.matches("#input-video input[type=file]")) abandon(); }, true);
  document.addEventListener("click", (e) => {
    if (e.target.closest("#examples .thumbnail-item, #input-video button[aria-label=Clear]")) abandon();
    const v = input();
    if (!v || !e.target.closest("#input-video")) return;
    if (e.target.closest('button[aria-label="Trim video to selection"]')) {
      home = v.currentTime;
      freeze(v);
      if (plan?.opened) plan = null;
      if (cut && cutShowing() && !plan) {
        e.stopImmediatePropagation();
        plan = {range: cut, apply: false, after: "restore", at: Math.min(cut.start + v.currentTime, cut.end)};
        restore();
      }
    }
    if (e.target.closest('button[aria-label="Reset video to initial value"]')) { e.stopImmediatePropagation(); if (cutShowing()) restore(); }
    const text = e.target.closest(".edit-buttons button")?.textContent.trim();
    if (text === "Cancel" && cut && !cutShowing()) plan = {range: cut, apply: true, after: "close"};
    if (text !== "Trim") return;
    e.stopImmediatePropagation();
    const [start, end] = ["left", "right"].map((side) => parseFloat(handle(side).style.left) / 100 * v.duration);
    if (pending) clearTimeout(pending.timer);
    const job = {start, end, done: false};
    job.timer = setTimeout(() => { if (!job.done) post("trim-info", "failed"); }, 60000);
    pending = job;
    post("trim-request", JSON.stringify({path: filePath(v), start, end, nonce: Date.now()}));
  }, true);
  const settle = (v, time, todo) => setTimeout(() => {
    if (input() !== v || !handle("left")) return thaw();
    if (todo) { drag("left", todo.range.start); drag("right", todo.range.end); }
    v.addEventListener("seeked", thaw, {once: true});
    v.currentTime = todo ? (todo.at ?? todo.range.start) : time;
    if (todo?.apply) setTimeout(() => { if (input() === v) textButton("Trim")?.click(); }, 100);
  }, 250);
  const verify = (v, job) => v.addEventListener("loadedmetadata", () => {
    if (job.done) return;
    job.done = true;
    clearTimeout(job.timer);
    if (Math.abs(v.duration - (job.end - job.start)) < 0.2) {
      cut = {start: job.start, end: job.end};
      post("trim-info", JSON.stringify({name: origin.name, ...cut}));
    } else {
      cut = null;
      post("trim-info", "failed");
    }
  }, {once: true});
  const reopen = () => { iconButton("Trim video to selection").click(); plan.opened = true; };
  const watchTrim = () => {
    const undo = iconButton("Reset video to initial value");
    if (undo) undo.disabled = !cutShowing();
    const v = input();
    if (!v || !v.src) return;
    const open = block().querySelector("#timeline");
    if (home !== null && block().querySelectorAll("#timeline img").length >= 10) { settle(v, home, plan); home = plan = null; }
    if (plan?.after === "close" && !plan.opened && !open) reopen();
    if (v.src === lastSrc) return;
    lastSrc = v.src;
    if (pending) { verify(v, pending); pending = null; }
    else if (plan?.after === "restore") { origin.src = v.src; post("trim-info", ""); if (!plan.opened) reopen(); }
    else { origin = {src: v.src, path: filePath(v), name: stem(filePath(v))}; cut = null; post("trim-info", ""); }
    block().toggleAttribute("data-cut", cutShowing());
  };
  new MutationObserver(watchTrim).observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ["src"]});
}"""
JS = JS.replace("__PREVIEWS__", str(OUTPUTS / "previews"))  # the folder of the tile posters, served through allowed_paths
HERO = "# ViDiHand2 Demo"
QUICK_START = """### Quick Start
- **Load a video**: upload one or pick an Example below. Trim with the scissors, ↺ to undo.
- **Camera**: estimate it with Depth Anything 3, or upload a camera JSON ([example](https://github.com/NTUYWANG103/ViDiHand/blob/main/datasets/sample/h2o_camera.json)).
- **Reconstruct Hands**: runs ViDiHand2 on every frame, with the progress in the results panel."""
RESULTS_GUIDE = """### Working with Results
- **Joints**: the 21 joints of each hand drawn over the video.
- **MANO (Joint Fit)**: MANO hand meshes fitted to those joints, one shape per frame.
- **Download Results**: a zip with the input, its camera JSON, both result videos and the MANO and joint NPZ."""
CAMERA = [("Estimate (Depth Anything 3)", "estimate"), ("Upload Camera JSON", "upload")]


def note():
    """The guide's note on the canvas the model runs on (from --resize)."""
    size = "at their own size" if RESIZE is None else f"at a {RESIZE}-pixel short side (aspect ratio kept)"
    return f"**Note**: videos run {size}, each side a multiple of 32. Results come back at the input resolution."


def short_side(value):
    """--resize: a positive number of pixels, or none."""
    if value.lower() == "none":
        return None
    if not value.isdigit() or int(value) <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number of pixels or none, got {value!r}")
    return int(value)


def reset(request: gr.Request):
    """A new input: bumps the session's revision and clears the results."""
    REVISION[request.session_hash] = REVISION.get(request.session_hash, 0) + 1
    return None, None, gr.DownloadButton(value=None, interactive=False, variant="secondary"), gr.Button(interactive=True)


def start(request: gr.Request):
    """Clears the results and disables the button for a run; returns the session's revision as the run's ticket."""
    return (None, None, gr.DownloadButton(value=None, interactive=False, variant="secondary"), gr.Button(interactive=False),
            REVISION.get(request.session_hash, 0))


def pick(event: gr.SelectData):
    """Loads the selected example with its camera JSON."""
    video, camera = SAMPLES[event.index]
    return video, gr.File(value=camera, visible=True), gr.Markdown(visible=False), "upload"


def build():
    """The demo page."""
    font = gr.themes.Font
    theme = gr.themes.Default(font=[font("system-ui"), font("-apple-system"), font("Segoe UI"), font("sans-serif")],
                              font_mono=[font("ui-monospace"), font("monospace")])
    with gr.Blocks(title="ViDiHand2", theme=theme, css=CSS, js=JS, delete_cache=(3600, KEEP)) as demo:
        gr.Markdown(HERO, elem_id="hero")
        gr.Markdown(note(), elem_classes="guide")
        with gr.Row():
            gr.Markdown(QUICK_START, elem_classes="guide")
            gr.Markdown(RESULTS_GUIDE, elem_classes="guide")
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### ① Video", elem_classes="step")
                video = gr.Video(sources=["upload"], height=390, show_label=False, elem_id="input-video")
                trim, restore = gr.Textbox(elem_id="trim-info"), gr.Textbox(elem_id="restore-video")
                trim_request = gr.Textbox(elem_id="trim-request")
                gr.Markdown("### ② Camera", elem_classes="step")
                source = gr.Radio(CAMERA, value="estimate", show_label=False, container=False, elem_id="camera")
                camera_file = gr.File(file_types=[".json"], type="filepath", show_label=False, visible=False, height=64, elem_id="camera-file")
                hint = gr.Markdown("Intrinsics are estimated from the video itself.", elem_id="camera-hint")
                button = gr.Button("Reconstruct Hands", variant="primary", size="lg")
                download = gr.DownloadButton("Download Results (.zip)", variant="secondary", size="lg", interactive=False)
            with gr.Column(scale=1):
                gr.Markdown("### ③ Results", elem_classes="step")
                joint_video = gr.Video(label="Joints", height=390, interactive=False, loop=True, elem_id="joint-video")
                mano_video = gr.Video(label="MANO (Joint Fit)", height=390, interactive=False, loop=True, elem_id="mano-video")
        gr.Markdown("### Examples", elem_classes="step")
        examples = gr.Gallery([(preview(v), NAMES.get(Path(v).stem, Path(v).stem)) for v, _ in SAMPLES], show_label=False,
                              columns=len(SAMPLES), height="auto", allow_preview=False, object_fit="cover", elem_id="examples")
        source.change(lambda s: (gr.File(visible=s == "upload"), gr.Markdown(visible=s == "estimate")), source, [camera_file, hint],
                      show_progress="hidden")
        results = [mano_video, joint_video, download]
        ticket = gr.State(None)
        running = button.click(start, None, results + [button, ticket], show_progress="hidden").then(
            run, [video, source, camera_file, trim, ticket], results, api_name="run")
        running.then(lambda: gr.Button(interactive=True), None, button, show_progress="hidden")
        for component in (video, source, camera_file):
            component.change(reset, None, results + [button], show_progress="hidden", cancels=[running])
        restoring = restore.change(restore_video, restore, video, show_progress="hidden", concurrency_limit=None)
        cutting = trim_request.change(cut_video, trim_request, [video, trim], show_progress="full", concurrency_limit=None)
        trim.change(trim_changed, trim, examples, show_progress="hidden", concurrency_limit=None)
        video.upload(lambda: (None, gr.Gallery(selected_index=None)), None, [camera_file, examples], show_progress="hidden",
                     cancels=[restoring, cutting])
        video.clear(lambda: gr.Gallery(selected_index=None), None, examples, show_progress="hidden", cancels=[restoring, cutting])
        examples.select(pick, None, [video, camera_file, hint, source], show_progress="hidden", cancels=[restoring, cutting])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve other machines")
    parser.add_argument("--resize", default=480, type=short_side, metavar="PIXELS|none",
                        help="the short side the model runs at (default 480), or none for the input size; each side a multiple of 32")
    args = parser.parse_args()
    RESIZE = args.resize
    expire()
    model, visualizer = load_model(), Visualizer(backend="gpu")
    load_estimator()
    show_time_left()
    build().queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, show_error=True,
                                                         allowed_paths=[str(OUTPUTS), str(ROOT / "datasets" / "sample")])
