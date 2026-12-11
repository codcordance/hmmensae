"""Export the held-out forecast and its black-and-white comparison video."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .infer import condition, load_weights, rollout
from .model import AUTONOMOUS, OBSERVED, RADIUS, Raster, simulate
from .train import TEST_SEED


FONT_DIR = Path.home() / ".local/share/fonts/latin-modern"
W, H, FPS = 2560, 1440, 30
PANEL = 518
PANEL_X = (104, 676, 1366, 1938)
PANEL_TOP = 431
SIM_INK, MODEL_INK, GRID, ANNOTATION = "#111111", "#595959", "#d4d4d4", "#515151"


@lru_cache(None)
def font(size, variant="regular"):
    return ImageFont.truetype(str(FONT_DIR / f"lmroman10-{variant}.otf"), size)


def choose_clips(reference):
    """Pick both scenes using only the simulator approach and first turn."""
    hits = reference[:, 1:, 2] != reference[:, :-1, 2]
    first = np.argmax(hits[:, OBSERVED - 1:], axis=1)
    last = reference[:, OBSERVED - 1]
    result = []
    for direction in (1, -1):
        appropriate_height = last[:, 1] > .75 if direction > 0 else last[:, 1] < .25
        earlier_turn = (first >= 5) & (first <= 10)
        inside_horizontally = (last[:, 0] > .19) & (last[:, 0] < .81)
        candidates = np.flatnonzero((last[:, 2] == direction) & appropriate_height & earlier_turn & inside_horizontally)
        if not len(candidates):
            raise RuntimeError("No suitable held-out approach.")
        result.append(int(candidates[0]))
    return result


@torch.inference_mode()
def collect(checkpoint_dir, output):
    config = json.loads((checkpoint_dir / "metrics.json").read_text())["config"]
    observer, conditioner, motion = load_weights(checkpoint_dir / "model.pt", "cuda")
    sample, _, _ = simulate(1024, OBSERVED + AUTONOMOUS, TEST_SEED, "cuda")
    indices = choose_clips(sample.cpu().numpy())
    truth = sample[indices]
    render = Raster(config["resolution"], "cuda")
    observed = torch.stack([render(clip[:OBSERVED])[0] for clip in truth])
    masses = (observed[0] > .75).sum(dim=(1, 2, 3))
    hidden_frame = torch.nonzero(masses == 0).flatten()
    frames = torch.cat((hidden_frame[:1], torch.tensor([OBSERVED - 1], device="cuda")))
    observation_examples = observed[0, frames]
    predicted_masks = observer(observation_examples).sigmoid()
    np.savez_compressed(output / "observation-audit.npz", frames=frames.cpu().numpy() + 1,
                        inputs=observation_examples[:, 0].cpu().numpy(),
                        masks=predicted_masks[:, 0].cpu().numpy())
    start = condition(observer, conditioner, observed)
    predictions, model_hits = rollout(motion, start, 1109)
    true_hits = truth[:, 1:, 2] != truth[:, :-1, 2]
    full_model = torch.cat((truth[:, :OBSERVED], predictions), dim=1)
    zeros = torch.zeros((len(truth), OBSERVED), dtype=torch.bool, device="cuda")
    np.savez_compressed(output / "video-trajectories.npz", truth=truth.cpu().numpy(),
                        model=full_model.cpu().numpy(),
                        truth_hits=torch.cat((zeros[:, :1], true_hits), dim=1).cpu().numpy(),
                        model_hits=torch.cat((zeros, model_hits), dim=1).cpu().numpy(),
                        clip_ids=indices, forecast_seed=1109, input_resolution=config["resolution"],
                        conditioning_frames=OBSERVED)
    np.save(output / "example-observations.npy", observed.cpu().numpy())
    print("Held-out clip indices:", indices, flush=True)


def render_disk(xy, size=PANEL):
    """Render the round disk and occluder at 1,024 pixels before downsampling."""
    native = 1024
    y = 1 - RADIUS - (1 - 2 * RADIUS) * xy[1]
    x = RADIUS + (1 - 2 * RADIUS) * xy[0]
    r = RADIUS * native
    disk = Image.new("L", (native, native), 12)
    d = ImageDraw.Draw(disk)
    x, y = x * native - .5, y * native - .5
    d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    d.rectangle((native // 32, native // 4, 31 * native // 32 - 1, 3 * native // 4 - 1), fill=127)
    return disk.resize((size, size), Image.Resampling.LANCZOS)


def trace(draw, left, right, y, series, p, t):
    bottom, top = y + 151, y
    draw.rectangle((left, top, right, bottom), outline=GRID)
    draw.rectangle((left + 1, top + 39, right - 1, bottom - 39), fill="#f3f3f3")
    frame_pos = np.linspace(left, right, len(series))
    boundary = frame_pos[OBSERVED - 1]
    for yy in range(top, bottom, 14):
        draw.line((boundary, yy, boundary, min(yy + 8, bottom)), fill=MODEL_INK, width=1)
    test_indices = range(OBSERVED - 1, t + 1)
    ref = list(zip(frame_pos[:t + 1], bottom - series[:t + 1] * (bottom - top), strict=True))
    if len(ref) > 1:
        draw.line(ref, fill=SIM_INK, width=3)
    for j in test_indices:
        if j > OBSERVED - 1 and j % 8 < 5:
            draw.line((frame_pos[j-1], bottom - p[j-1] * (bottom - top),
                       frame_pos[j], bottom - p[j] * (bottom - top)), fill=MODEL_INK, width=4)
    cursor = frame_pos[t]
    draw.line((cursor, top - 2, cursor, bottom + 2), fill="#777777", width=2)


def base_canvas():
    scene = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(scene)
    d.text((104, 61), "Learning to bounce", font=font(111, "bold"), fill=SIM_INK)
    d.text((108, 194), "A round disk, two held-out clips, and a learned transition through occlusion.",
           font=font(39), fill=ANNOTATION)
    d.line((104, 275, 2456, 275), fill=SIM_INK, width=2)
    for case, text in enumerate(("Upper-wall approach", "Lower-wall approach")):
        xs = PANEL_X[2 * case:2 * case + 2]
        d.text((xs[0], 312), text, font=font(51, "bold"), fill=SIM_INK)
        d.text((xs[0], 376), "Simulator", font=font(35), fill=SIM_INK)
        d.text((xs[1], 376), "Learned model", font=font(35), fill=SIM_INK)
        for x in xs:
            d.rectangle((x - 1, PANEL_TOP - 1, x + PANEL, PANEL_TOP + PANEL), outline=SIM_INK, width=2)
        d.text((xs[0], 1039), "Height", font=font(33, "italic"), fill=SIM_INK)
        d.text((xs[0], 1242), "1", font=font(26), fill=ANNOTATION)
        d.text((xs[1] + PANEL, 1242), "576", font=font(26), fill=ANNOTATION, anchor="ra")
    d.line((104, 1301, 2456, 1301), fill=SIM_INK, width=2)
    d.text((104, 1327), "Solid line for simulator, dashed line for forecast. The two trajectories use independent noise.",
           font=font(35), fill=SIM_INK)
    return scene


def video_frame(base, arrays, t):
    truth, model, true_hits, model_hits = arrays
    scene = base.copy()
    d = ImageDraw.Draw(scene)
    conditioning = t < OBSERVED
    stage = "Observed" if conditioning else "Autonomous"
    current = t + 1 if conditioning else t - OBSERVED + 1
    total = OBSERVED if conditioning else AUTONOMOUS
    d.rectangle((1826, 80, 2456, 215), outline=SIM_INK, width=2)
    d.text((1870, 98), stage, font=font(53, "bold"), fill=SIM_INK)
    d.text((2410, 116), f"{current} / {total}", font=font(46), fill=SIM_INK, anchor="ra")
    d.text((1872, 164), f"Frame {t + 1} of {OBSERVED + AUTONOMOUS}", font=font(27), fill=ANNOTATION)
    for case in range(2):
        xs = PANEL_X[case * 2:case * 2 + 2]
        for col, (track, hits) in enumerate(((truth, true_hits), (model, model_hits))):
            x = xs[col]
            pane = render_disk(track[case, t])
            scene.paste(pane, (x, PANEL_TOP))
            if not conditioning:
                visible_hits = hits[case, max(OBSERVED, t - 4):t + 1]
                if visible_hits.any():
                    hit_t = max(OBSERVED, t - 4) + int(np.flatnonzero(visible_hits)[-1])
                    edge = PANEL_TOP - 1 if track[case, hit_t, 1] > .5 else PANEL_TOP + PANEL
                    d.line((x + 2, edge, x + PANEL - 2, edge), fill=SIM_INK, width=5)
                n = int(hits[case, OBSERVED:t + 1].sum())
                d.text((x, 970), f"{n} turn{'s' if n != 1 else ''} in the forecast window",
                       font=font(30), fill=ANNOTATION)
            elif col:
                d.text((x, 970), "Conditioning on observed frames", font=font(30), fill=ANNOTATION)
        trace(d, xs[0], xs[1] + PANEL, 1082, truth[case, :, 1], model[case, :, 1], t)
    return scene


def contact_sheet(output, truth, forecast):
    steps = (1, 8, 32, 128, 512)
    size, step_x, first_x, step_y = 258, 286, 333, 294
    im = Image.new("RGB", (1780, 1415), "white")
    d = ImageDraw.Draw(im)
    d.text((67, 42), "Autonomous frames", font=font(80, "bold"), fill=SIM_INK)
    d.text((68, 140), "After 64 observations. The simulator and forecast use independent noise.",
           font=font(36), fill=ANNOTATION)
    d.line((67, 194, 1735, 194), fill=SIM_INK, width=2)
    for i, step in enumerate(steps):
        d.text((first_x + i * step_x, 209), f"Step {step}", font=font(36, "bold"), fill=SIM_INK)
    for case in range(2):
        group = "Upper-wall clip" if case == 0 else "Lower-wall clip"
        for kind, data in enumerate((truth, forecast)):
            y = 254 + (2*case + kind) * step_y
            label = "Simulator" if kind == 0 else "Learned model"
            d.text((67, y + 74), group, font=font(36, "bold"), fill=SIM_INK)
            d.text((67, y + 122), label, font=font(34, "italic"), fill=ANNOTATION)
            for i, step in enumerate(steps):
                x = first_x + i * step_x
                pane = render_disk(data[case, OBSERVED + step - 1], size)
                im.paste(pane, (x, y))
    im.save(output / "autonomous-frames.png", optimize=True)


def render(output):
    with np.load(output / "video-trajectories.npz") as source:
        arrays = tuple(source[k] for k in ("truth", "model", "truth_hits", "model_hits"))
    contact_sheet(output, *arrays[:2])
    base = base_canvas()
    target = output / "learning-to-bounce.mp4"
    temp = target.with_suffix(".tmp.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-c:v", "libx264",
               "-threads", "4", "-preset", "fast", "-pix_fmt", "yuv420p", "-crf", "17", "-an",
               "-movflags", "+faststart", str(temp)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for t in range(OBSERVED + AUTONOMOUS):
            image = video_frame(base, arrays, t)
            if t == OBSERVED + 8:
                image.save(output / "video-poster.png", optimize=True)
            raw = image.tobytes()
            hold = 24 if t == 0 else 29 if t == OBSERVED - 1 else 39 if t == OBSERVED + AUTONOMOUS - 1 else 1
            for _ in range(hold):
                writer.stdin.write(raw)
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, command)
    temp.replace(target)
    print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        collect(args.checkpoint_dir, args.output)
    if not args.collect_only:
        render(args.output)


if __name__ == "__main__":
    main()
