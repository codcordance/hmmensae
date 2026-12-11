"""Fine-tune the original VRNN using sampled multi-frame image forecasts.

The starting weights come from OVSMC. The additional objective scores predictive
sequences against videos and feeds generated pixels back into the same encoder.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from . import parametres_transition, proposer, restaurer_reseaux, sauvegarder, copier_reseaux
from .donnees import ECART_TYPE
from .haute_resolution import DisqueSousPixels, VideoHauteResolution, adapter_reseaux
from .reseaux import construire_reseaux


def disk_loss(observation, logits, foreground_weight, centroid_weight):
    truth = observation[:, None].float()
    logits = logits.float().clamp(-math.log(999_999), math.log(999_999))
    terms = F.softplus(logits) - truth * logits
    weights = 1 + (foreground_weight - 1) * (truth > .75)
    pixel_loss = (terms * weights).sum((2, 3, 4)) / weights.sum((2, 3, 4)) * 1024
    if not centroid_weight:
        return pixel_loss

    # The target centroid is measured from the white pixels of the frame.
    # Fully or substantially occluded frames do not supply a location target.
    phase = math.isqrt(logits.shape[2])
    res = 32 * phase
    pos = (torch.arange(res, dtype=logits.dtype, device=logits.device) + .5) / res
    shape = logits.shape[:2]
    rgb = F.pixel_shuffle(logits.flatten(0, 1), phase)[:, 0].unflatten(0, shape).sigmoid()
    target = F.pixel_shuffle(observation, phase)[:, None, 0].float()
    target_weights = target > .75
    estimated = rgb.pow(4) * (target != .5)
    mass = estimated.sum((-2, -1)).clamp_min(1e-5)
    mass_target = target_weights.sum((-2, -1))
    dx = (estimated.sum(-2) * pos).sum(-1) / mass
    dy = (estimated.sum(-1) * pos).sum(-1) / mass
    tx = (target_weights.sum(-2) * pos).sum(-1) / mass_target.clamp_min(1)
    ty = (target_weights.sum(-1) * pos).sum(-1) / mass_target.clamp_min(1)
    enough_foreground = mass_target > .004 * res ** 2
    location_error = .25 * (dx - tx).square() + (dy - ty).square()
    return pixel_loss + centroid_weight * location_error * enough_foreground


def memory(nets, latent, embedding, state):
    features = torch.cat((latent, embedding), dim=1).unsqueeze(1)
    return nets["gru"](features, state.unsqueeze(0).contiguous())[1][0]


@torch.no_grad()
def inference_prefix(nets, observations, noise, hidden):
    batches, context = observations.shape[:2]
    encoded = nets["encodeur"](observations.flatten(0, 1)).reshape(batches, context, -1)
    for t in range(context):
        obs = encoded[:, t]
        mean, scale = proposer(nets, hidden, obs)
        latent = nets["transformation_latente"](mean + scale * noise[:, t])
        hidden = memory(nets, latent, obs, hidden)
    return hidden


def autoregressive_loss(nets, hidden, observations, noise, foreground_weight, centroid_weight, score):
    batch, samples = noise.shape[:2]
    hidden = hidden.repeat_interleave(samples, dim=0)
    total = hidden.new_zeros((batch, samples))
    for t, obs in enumerate(observations.unbind(1)):
        mean, scale = parametres_transition(nets, hidden)
        state = mean + scale * noise[:, :, t].flatten(0, 1)
        latent = nets["transformation_latente"](state)
        logits = nets["decodeur"](torch.cat((latent, hidden), dim=1))
        total = total + score(obs, logits.unflatten(0, (batch, samples)), foreground_weight, centroid_weight)
        embedded = nets["encodeur"](logits.float().sigmoid().bfloat16())
        hidden = memory(nets, latent, embedded, hidden)
    # Soft minimum gives a coherent trajectory most of the gradient while retaining
    # a nonzero contribution from every sampled continuation.
    scale = 12
    return scale * (math.log(samples) - torch.logsumexp(-total / (scale * observations.shape[1]), dim=1)).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--checkpoint", type=int, required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--particles", type=int, default=4)
    ap.add_argument("--context", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--weight", type=float, default=16)
    ap.add_argument("--centroid-weight", type=float, default=0, help="Image-derived location penalty.")
    args = ap.parse_args()
    torch.set_num_threads(2)
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.source / "execution.json").read_text())
    params = config["parametres"]
    n = args.checkpoint
    res = params["resolution"]
    diameter = float(params["agent"].removeprefix("disque_diametre_").removesuffix("pct")) / 100
    video = VideoHauteResolution(n, res, params["graine_video"], disque=True, diametre=diameter,
                                  bruit=params.get("bruit", ECART_TYPE))
    raster = DisqueSousPixels(video, device)
    images = torch.compile(torch.vmap(raster._image), fullgraph=True, dynamic=False)
    coords = torch.as_tensor(video.bornes, device=device)
    keys = ("transition_commune", "transition_mu", "transition_sigma", "transformation_latente", "decodeur", "gru")
    torch.manual_seed(42)
    nets = construire_reseaux(device)
    adapter_reseaux(nets, res, device, compact=True)
    restaurer_reseaux(nets, torch.load(args.source / f"poids-{args.checkpoint:06d}.pt", map_location="cpu", weights_only=True))
    for key, net in nets.items():
        net.eval().requires_grad_(key in keys)
    nets["gru"].train()
    parameters = [p for key in keys for p in nets[key].parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=6e-5, fused=True, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1.2e-5)
    rng = torch.Generator(device=device).manual_seed(16821)
    score = torch.compile(disk_loss, fullgraph=True, dynamic=False) if args.centroid_weight else disk_loss
    history = []
    start = perf_counter()
    count = args.context + args.horizon
    dt = torch.arange(count, device=device)
    for t in range(1, args.steps + 1):
        indices = torch.randint(n - count + 1, (args.batch, 1), generator=rng, device=device)
        frames = images(coords[indices + dt].flatten(0, 1)[:, None]).unflatten(0, (args.batch, count)).squeeze(2)
        prefix_noise = torch.randn(args.batch, args.context, 128, generator=rng, device=device)
        hidden_initial = torch.randn(args.batch, 32, generator=rng, device=device)
        hidden = inference_prefix(nets, frames[:, :args.context], prefix_noise, hidden_initial)
        noise = torch.randn(args.batch, args.particles, args.horizon, 128, device=device, generator=rng)
        loss = autoregressive_loss(nets, hidden, frames[:, args.context:], noise, args.weight, args.centroid_weight, score)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 20)
        optimizer.step()
        schedule.step()
        if t % 100 == 0 or t == args.steps:
            history.append(dict(update=t, loss=float(loss.detach()), gradient_norm=float(norm),
                                elapsed=perf_counter()-start))
            print(f"{t}/{args.steps} updates · {history[-1]}", flush=True)
        if t in {args.steps // 2, args.steps}:
            sauvegarder(copier_reseaux(nets), args.output / f"poids-{t:06d}.pt")
    params.update(images=n, checkpoint_final=args.steps, initialization=f"OVSMC checkpoint {args.checkpoint}",
                  image_autoregressive_finetuning=dict(windows=args.steps*args.batch,
                      samples=args.particles, context=args.context, horizon=args.horizon,
                      foreground_weight=args.weight, centroid_weight=args.centroid_weight, seconds=perf_counter()-start))
    config["parametres"] = params
    (args.output / "execution.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "finetuning.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
