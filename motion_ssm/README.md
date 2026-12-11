# Learning to bounce

A neural state-space model for a moving disk under partial occlusion. A CNN learns a visible-disk mask, a GRU estimates the last state from 64 grayscale observations, and a learned ReLU transition advances the state for 512 frames. The simulator provides segmentation masks, positions and proposed displacements during training. The model uses a fixed grayscale renderer to display its forecasts.

## Train

From the repository root in Linux or WSL2, with the NVIDIA GPU available:

```bash
uv run --locked --project torch --group notebook python -m motion_ssm.train \
  --resolution 256 --vision-steps 1024 --conditioner-steps 1700 --motion-steps 1000 \
  --windows 8192 --test-clips 1024 --seed 17 --dice-weight .75 --focal --final \
  --output results/consistent-motion/reproduction
```

The training command writes weights, learning curves and results from the independent test split. The video renderer uses Latin Modern Roman from `~/.local/share/fonts/latin-modern/` and FFmpeg.

## Forecast

Supply a NumPy array shaped `(clips, 64, 1, 256, 256)` with grayscale values between 0 and 1.

```bash
uv run --locked --project torch python -m motion_ssm.infer \
  path/to/model.pt path/to/observations.npy forecast.npz
```

The archive contains the conditioned state, 512 forecast states per clip and the inferred bounce events. Each state contains horizontal position, vertical height and the sign of vertical motion.

## Pixel predictions

The pixel model adds a neural decoder to the recurrent state-space model. It learns
the foreground and static scene from complete simulated images. The shape, opacity
and intensity fields are learned by gradient descent. Coordinate grids define the
output sampling lattice. Forecast images come directly from the decoder.

Train the decoder at native resolution on the GPU:

```bash
uv run --locked --project torch --group notebook python -m motion_ssm.pixels \
  results/pixel-forecast/full-2048 --frames 262144 --resolution 2048 --batch 16
```

The combined checkpoint connects the trained encoder, recurrent conditioner,
motion transition and decoder. Use the same 64-frame float32 input format as above
to create an unsigned 8-bit NumPy array with shape
`(clips, 512, 2048, 2048)`. The file is written one step at a time.

```bash
uv run --locked --project torch python -m motion_ssm.pixel_infer \
  path/to/pixel-model.pt path/to/observations.npy forecasts.npy
```

Pixel-based validation uses `motion_ssm.verify_pixels`. It measures visible disk
centroids in the decoded arrays and detects reversals from those measurements.
