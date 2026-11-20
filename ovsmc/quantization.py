"""Two CUDA kernels for dynamic tensorwise FP8 scaling and conversion."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_maxima(source, maxima, elements, columns, row_stride, column_stride, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    index = tile * BLOCK + tl.arange(0, BLOCK)
    offset = index // columns * row_stride + index % columns * column_stride
    values = tl.load(source + offset, index < elements, other=0.0)
    tl.store(maxima + tile, tl.max(tl.abs(values)))


@triton.jit
def _quantize_tiles(source, maxima, output, scale, elements, columns, row_stride, column_stride, tiles,
                    BLOCK: tl.constexpr, REDUCTION_SIZE: tl.constexpr, LIMIT: tl.constexpr):
    tile = tl.program_id(0)
    candidates = tl.arange(0, REDUCTION_SIZE)
    local_maxima = tl.load(maxima + candidates, candidates < tiles, other=0.0)
    divisor = tl.maximum(tl.max(local_maxima), 1e-12) / LIMIT
    index = tile * BLOCK + tl.arange(0, BLOCK)
    offset = index // columns * row_stride + index % columns * column_stride
    values = tl.load(source + offset, index < elements, other=0.0)
    normalized = tl.clamp(tl.div_rn(values, divisor), -LIMIT, LIMIT)
    tl.store(output + index, normalized, index < elements)
    tl.store(scale, divisor, tile == 0)


def quantize_tensor(values, *, dtype=torch.float8_e4m3fn):
    block = 512
    tiles = triton.cdiv(values.numel(), block)
    maxima = values.new_empty(tiles)
    scale = values.new_empty(())
    output = torch.empty(values.shape, dtype=dtype, device=values.device)
    layout = (values.numel(), values.size(1), *values.stride())
    _tile_maxima[(tiles,)](values, maxima, *layout, BLOCK=block)
    _quantize_tiles[(tiles,)](values, maxima, output, scale, *layout, tiles,
                              BLOCK=block, REDUCTION_SIZE=triton.next_power_of_2(tiles),
                              LIMIT=torch.finfo(dtype).max)
    return output, scale
