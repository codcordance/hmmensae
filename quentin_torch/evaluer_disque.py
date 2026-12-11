"""Compare held-out autonomous trajectories from the 2048-pixel OVSMC checkpoints."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import parametres_transition, proposer, restaurer_reseaux
from .donnees import positions_video
from .haute_resolution import DisqueSousPixels, VideoHauteResolution, adapter_reseaux
from .reseaux import construire_reseaux


OBSERVED = 64
AUTONOMOUS = 512
TOTAL = OBSERVED + AUTONOMOUS
SCENE_SEED = 203
DRAW_SEEDS = (531, 853, 1217, 3251)
TILE = 256
CHECKPOINTS = (10000, 50000, 100000, 262144)


def held_out_scenes():
    video = VideoHauteResolution(8000, 2048, SCENE_SEED, disque=True)
    heights = np.array([y for _, y in positions_video(len(video.bornes), SCENE_SEED)])
    scenes = []
    for edge, near in (("Upper wall", heights > 4.6), ("Lower wall", heights < 0.4)):
        turn = ((heights[1:-1] > heights[:-2]) & (heights[1:-1] > heights[2:]) if edge == "Upper wall"
                else (heights[1:-1] < heights[:-2]) & (heights[1:-1] < heights[2:]))
        for t in np.flatnonzero(near[1:-1] & turn) + 1:
            start = int(t) - OBSERVED - 7
            if start < OBSERVED or start + TOTAL > len(heights):
                continue
            if any(abs(start - prior) < TOTAL for _, prior in scenes):
                continue
            section = heights[start + OBSERVED - 4:start + OBSERVED]
            close = (3.8 < section[-1] < 4.6 and section[-1] > section[0] if edge == "Upper wall"
                     else 0.4 < section[-1] < 1.2 and section[-1] < section[0])
            if close and video.pixels_visibles(start + OBSERVED - 1, start + OBSERVED).item() > 3000:
                scenes.append((edge, start))
                break
        else:
            raise ValueError(f"No suitable held-out scene for {edge}")
    return video, scenes, heights


def thumbnail(pixels):
    # Average fine pixel phases without shuffling the native 2048 × 2048 lattice.
    grid = pixels.permute(0, 2, 3, 1).unflatten(-1, (8, 8, 8, 8))
    return grid.mean(dim=(4, 6)).transpose(2, 3).reshape(len(pixels), TILE, TILE).mul(255).round().byte()


@torch.inference_mode()
def predict(reseaux, encoded, render, reference, seed_offset):
    frames = torch.empty((TOTAL, TILE, TILE), dtype=torch.uint8, device="cuda")
    heights = torch.empty((len(DRAW_SEEDS), TOTAL), device="cuda")
    conditioning = torch.as_tensor(reference[:OBSERVED], device="cuda")
    h, innovations = [], []
    for seed in DRAW_SEEDS:
        rng = torch.Generator(device="cuda").manual_seed(seed + seed_offset)
        h.append(torch.randn(32, generator=rng, device="cuda"))
        innovations.append(torch.randn((TOTAL, 128), generator=rng, device="cuda"))
    h, innovations = torch.stack(h), torch.stack(innovations)
    yr = (render.cases[:, None] * render.facteur + render.phase).float()
    ocultation = render.fond[None, :, :, None, None]
    for t in range(TOTAL):
        if t < OBSERVED:
            enc = encoded[t:t + 1]
            mean, scale = proposer(reseaux, h, enc)
            next_encoding = enc.expand(len(h), -1)
            frames[t] = conditioning[t]
            heights[:, t] = torch.nan
        else:
            mean, scale = parametres_transition(reseaux, h)
        z = reseaux["transformation_latente"](mean + scale * innovations[:, t])
        if t >= OBSERVED:
            logits = reseaux["decodeur"](torch.cat((z, h), dim=1))
            pixels = logits.float().sigmoid()
            next_encoding = reseaux["encodeur"](pixels.bfloat16())
            frames[t] = thumbnail(pixels[:1])[0]
            foreground = logits > 0.405465
            packed = foreground.permute(0, 2, 3, 1).unflatten(-1, (64, 64)) & ~ocultation
            row_counts = packed.sum(dim=(2, 4), dtype=torch.float32)
            mass = row_counts.sum(dim=(1, 2))
            center = (row_counts * (yr + 0.5)).sum(dim=(1, 2)) / mass.clamp_min(1)
            y = 5 * (1 - (center / 2048 - 0.025) / 0.95)
            valid = (mass > 1000) & (mass < 18000)
            heights[:, t] = torch.where(valid, y.clamp(0, 5), torch.nan)
        gru_input = torch.cat((z, next_encoding), dim=1).unsqueeze(1)
        _, state = reseaux["gru"](gru_input, h.unsqueeze(0).contiguous())
        h = state[0]
    return frames.cpu().numpy(), heights.cpu().numpy()


def count_turns(series, upper):
    """Count three-frame direction reversals near the wall while the disk is visible."""
    upper_series = series if upper else 5 - series
    last = -99
    events = []
    for t in range(OBSERVED + 3, len(series) - 3):
        context = upper_series[t - 3:t + 4]
        if (t - last >= 12 and np.isfinite(context).all() and context[3] >= 4.25
                and context[3] - context[0] >= .15 and context[3] - context[-1] >= .15):
            last = t
            events.append(t)
    return events


def render_video(output, checkpoints, names, reference, movies, y_sim, y_model):
    width, height = 1712, 1100
    bg, grid, paper = "#101922", "#384c5b", "#edf2f5"
    muted, true_color, forecast_color = "#a8bbca", "#7fdacb", "#ffbb7c"
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
    def font(size, bold=False):
        return ImageFont.truetype(font_path.format("-Bold" if bold else ""), size)

    title, heading, normal, small = font(58, True), font(24, True), font(20), font(16)
    target = output / "ovsmc-2048-autonomous.mp4"
    temporary = target.with_suffix(".tmp.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", "30", "-i", "-", "-c:v", "libx264",
               "-threads", "4", "-preset", "fast", "-pix_fmt", "yuv420p", "-crf", "18",
               "-movflags", "+faststart", str(temporary)]
    base = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(base)
    d.text((70, 38), "Does the learned agent bounce?", fill=paper, font=title)
    d.text((74, 113), "Held-out clips · 2,048 × 2,048 · same latent draws at each checkpoint", fill=muted, font=normal)
    d.line((74, 161, 1638, 161), fill=grid, width=2)
    d.text((74, 1061), "Each orange trace shows the detected disk height. Gaps mark frames with no reliable detection.", font=small, fill=muted)
    headings = ["Simulator", *(f"{count:,} frames" for count in checkpoints)]
    for row, edge in enumerate(names):
        top = 185 + row * 437
        d.text((74, top), edge, fill=paper, font=heading)
        for i, label in enumerate(headings):
            x = 74 + i * 311
            color = true_color if i == 0 else forecast_color
            d.text((x, top + 34), label, fill=color, font=normal)
            y = top + 330
            d.rectangle((x, y, x + TILE, y + 75), outline=grid)
            d.rectangle((x + 1, y + 19, x + TILE - 1, y + 56), fill="#1e2d37")
            for yt in range(y, y + 75, 8):
                xx = x + OBSERVED * TILE / (TOTAL - 1)
                d.line((xx, yt, xx, yt + 4), fill=muted)

    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for t in range(TOTAL):
            image = base.copy()
            d = ImageDraw.Draw(image)
            if t < OBSERVED:
                stage, color = f"Conditioning · {t + 1:02d}/{OBSERVED}", true_color
            else:
                stage, color = f"Autonomous · {t - OBSERVED + 1:03d}/{AUTONOMOUS}", forecast_color
            d.text((1638, 117), stage, font=heading, fill=color, anchor="ra")
            for row in range(len(names)):
                top = 185 + row * 437
                tiles = [reference[row][t], *(array[row][t] for array in movies)]
                traces = [y_sim[row], *(array[row][0] for array in y_model)]
                for i, (pixels, trace) in enumerate(zip(tiles, traces, strict=True)):
                    x, y = 74 + i * 311, top + 330
                    image.paste(Image.fromarray(pixels), (x, top + 64))
                    values = trace[:t + 1]
                    seq = np.arange(len(values))
                    for segment in np.split(seq, np.flatnonzero(~np.isfinite(values))):
                        segment = segment[np.isfinite(values[segment])]
                        if len(segment) > 1:
                            xy = zip(x + segment * TILE / (TOTAL - 1), y + (5 - values[segment]) * 15, strict=True)
                            d.line(list(xy), fill=true_color if i == 0 else forecast_color, width=2)
                    cursor = x + t * TILE / (TOTAL - 1)
                    d.line((cursor, y, cursor, y + 75), fill=paper)
            process.stdin.write(image.tobytes())
            if t == OBSERVED + 8:
                image.save(output / "preview.png")
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    temporary.replace(target)
    return target


def sync_evaluation(run_path, movie, metadata):
    config = json.loads((run_path / "execution.json").read_text())
    training = config["parametres"]
    if training["mode_wandb"] != "online":
        return
    import wandb

    settings = wandb.Settings(disable_code=True, disable_git=True, save_code=False, console="off")
    summary = wandb.Table(columns=["Training frames", "Wall", "Sample seed", "Reference turns", "Detected turns",
                                   "Fraction with a detected disk"])
    for count, checkpoint in metadata["checkpoints"].items():
        for wall, result in checkpoint.items():
            for seed, turns, visible in zip(metadata["draw_seeds"][wall], result["model_turns_by_draw"],
                                            result["visible_fraction_by_draw"], strict=True):
                summary.add_data(int(count), wall, seed, result["reference_turns"], turns, visible)
    with wandb.init(project=training["projet"], entity=training["entite"], mode="online", settings=settings,
                    id=f"{config['identifiant']}-eval", resume="allow", job_type="autonomous-evaluation",
                    name="Quentin OVSMC · 2048 px · autonomous forecast", dir=str(movie.parent),
                    config=dict(training_run=config["identifiant"], observed=OBSERVED, autonomous=AUTONOMOUS,
                                scene_seed=SCENE_SEED, turns=metadata["turns"])) as run:
        run.log({"media/checkpoint_comparison": wandb.Video(str(movie), format="mp4"),
                 "media/preview": wandb.Image(str(movie.parent / "preview.png")),
                 "evaluation/visible_reversals": summary})
        print(f"Evaluation: {run.url}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", nargs="+", type=int, default=CHECKPOINTS)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    output = args.run / "autonomous"
    output.mkdir(exist_ok=True)
    video, scenes, all_heights = held_out_scenes()
    render = DisqueSousPixels(video, "cuda")
    nets = construire_reseaux("cuda")
    adapter_reseaux(nets, video.resolution, "cuda", compact=True)
    for module in nets.values():
        module.eval()
    centers = torch.as_tensor(video.bornes, device="cuda")
    reference, observed, y_sim = [], [], []
    with torch.inference_mode():
        for _, start in scenes:
            previews = []
            for t in range(TOTAL):
                pixels = render.image(centers[start + t:start + t + 1])
                previews.append(thumbnail(pixels.float())[0])
            reference.append(torch.stack(previews).cpu().numpy())
            observed.append(centers[start:start + OBSERVED])
            y_sim.append(all_heights[start:start + TOTAL])
    movies, traces, scores = [], [], {}
    for count in args.checkpoint:
        weights = torch.load(args.run / f"poids-{count:06d}.pt", weights_only=True, map_location="cpu")
        restaurer_reseaux(nets, weights)
        current, trajectory = [], []
        for i, data in enumerate(observed):
            with torch.inference_mode():
                nets["encodeur"].rendu = render
                encoded = nets["encodeur"](data)
                nets["encodeur"].rendu = None
            frames, heights = predict(nets, encoded, render, reference[i], 100 * i)
            current.append(frames)
            trajectory.append(heights)
        movies.append(current)
        traces.append(trajectory)
        scores[str(count)] = {
            edge: {"reference_turns": len(count_turns(y_sim[i], i == 0)),
                   "model_turns_by_draw": [len(count_turns(draw, i == 0)) for draw in trajectory[i]],
                   "visible_fraction_by_draw": np.isfinite(trajectory[i][:, OBSERVED:]).mean(1).tolist()}
            for i, (edge, _) in enumerate(scenes)
        }
        print(f"{count:,} training frames · {scores[str(count)]}", flush=True)
    seeds = {wall: [seed + 100 * i for seed in DRAW_SEEDS] for i, (wall, _) in enumerate(scenes)}
    metadata = dict(observed=OBSERVED, autonomous=AUTONOMOUS, scene_seed=SCENE_SEED, draw_seeds=seeds,
                    starts=dict(scenes), checkpoints=scores,
                    turns="Visible height above 4.25/5 toward each wall with three-frame reversal")
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez_compressed(output / "heights.npz", simulator=y_sim, model=traces)
    movie = render_video(output, args.checkpoint, [edge for edge, _ in scenes], reference, movies, y_sim, traces)
    if not args.no_wandb:
        sync_evaluation(args.run, movie, metadata)


if __name__ == "__main__":
    main()
