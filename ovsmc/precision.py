"""Mixed-precision projections with FP32 master weights."""

import torch
from torch import nn
from torch.nn import functional as F

from .quantization import quantize_tensor


def aligned_mm_inputs(left, right):
    rows, inner = left.shape
    columns = right.shape[1]
    if rows % 16 or inner % 16:
        left = F.pad(left, (0, -inner % 16, 0, -rows % 16))
    if inner % 16 or columns % 16:
        right = F.pad(right, (0, -columns % 16, 0, -inner % 16))
    return left, right


class _Float8Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight):
        ctx.rows, ctx.width = inputs.shape
        ctx.outputs = weight.shape[0]
        ctx.dtype = inputs.dtype
        left, right = aligned_mm_inputs(inputs, weight.T)
        x, x_scale = quantize_tensor(left)
        w, w_scale = quantize_tensor(right.T)
        ctx.save_for_backward(x, w, x_scale, w_scale)
        result = torch._scaled_mm(x, w.T, x_scale, w_scale, out_dtype=ctx.dtype)
        return result[:ctx.rows, :ctx.outputs]

    @staticmethod
    def backward(ctx, gradient):
        x, w, x_scale, w_scale = ctx.saved_tensors
        if ctx.rows != x.shape[0] or ctx.outputs != w.shape[0]:
            gradient = F.pad(gradient, (0, w.shape[0] - ctx.outputs, 0, x.shape[0] - ctx.rows))
        g, gradient_scale = quantize_tensor(gradient)
        grad_inputs = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_inputs = torch._scaled_mm(g, w.T.contiguous().T, gradient_scale, w_scale, out_dtype=ctx.dtype)
            grad_inputs = grad_inputs[:ctx.rows, :ctx.width]
        if ctx.needs_input_grad[1]:
            grad_weight = torch._scaled_mm(g.T.contiguous(), x.T.contiguous().T, gradient_scale, x_scale,
                                          out_dtype=ctx.dtype)
            grad_weight = grad_weight[:ctx.outputs, :ctx.width].contiguous()
        return grad_inputs, grad_weight


class Float8Linear(nn.Linear):
    """Use scaled E4M3 for forward and backward matrix products."""

    def forward(self, inputs):
        projected = _Float8Projection.apply(inputs, self.weight)
        return projected + self.bias


class BFloat16Linear(nn.Linear):
    """Compute a projection in BF16 and restore the input dtype."""

    def forward(self, inputs):
        with torch.autocast(inputs.device.type, dtype=torch.bfloat16):
            return super().forward(inputs).to(inputs.dtype)
