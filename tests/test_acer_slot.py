"""Independent probability-space oracle and VJPs for the two-axis ACER operator."""
import math

import pytest
import torch

from shifted_attention.acer_slot import slot_attention


def explicit_assignment(q, k, v, m, e, lag, start=0):
    """Dense, small-test definition. Normalize positive masses, not log-softmax twice."""
    affinities = torch.einsum("bhcud,bhvd->bhcuv", q, k) / math.sqrt(q.shape[-1])
    support = m[:, None, :, :, None] & e[:, None, None, None, :]
    # Compute column shares at each fixed target/evidence pair; mask empty columns
    # before forming exp. The subtracted per-column shift is a numerical gauge.
    colmax = affinities.masked_fill(~support, -torch.inf).amax(2, keepdim=True)
    shift = torch.where(support, affinities - colmax.detach(), 0.0)
    numer = torch.where(support, shift.exp(), 0.0)
    mass = numer.sum(2, keepdim=True)
    beta = numer / torch.where(mass > 0, mass, 1.0)
    radius = (lag.shape[-1] - 1) // 2
    offsets = torch.arange(q.shape[-2], device=q.device)[:, None] + start
    offsets = offsets - torch.arange(k.shape[-2], device=q.device)
    relative = lag[:, offsets.clamp(-radius, radius) + radius]
    distorted = beta * relative.exp()[None, :, None]
    total = distorted.sum(-1, keepdim=True)
    weight = distorted / torch.where(total > 0, total, 1.0)
    return torch.einsum("bhcuv,bhvd->bhcud", weight, v), beta, weight


def test_hand_calculation_and_competitor_gradient():
    # Q rows store two affinities, the first two keys read these coordinates.
    q = torch.zeros(1, 1, 3, 1, 8, dtype=torch.float64)
    q[0, 0, :, 0, :2] = torch.tensor([[3., 0.], [2., 2.], [0., 1.]]) * math.sqrt(8)
    q.requires_grad_()
    k = torch.eye(8, dtype=q.dtype)[:2][None, None]
    m = torch.ones(1, 3, 1, dtype=torch.bool)
    e = torch.ones(1, 2, dtype=torch.bool)
    lag = torch.zeros(1, 17, dtype=q.dtype)
    output = slot_attention(q, k, k, m, e, lag, backend="tiled")
    expected, beta, weight = explicit_assignment(q, k, k, m, e, lag)
    torch.testing.assert_close(output, expected, rtol=1e-8, atol=1e-9)
    torch.testing.assert_close(beta.sum(2), torch.ones_like(beta.sum(2)))
    torch.testing.assert_close(weight.sum(-1), torch.ones_like(weight.sum(-1)))
    assert abs(output[0, 0, 1, 0, 0].item() - .2806) < 5e-5
    grad, = torch.autograd.grad(output[0, 0, 1, 0, 0], q)
    assert grad[0, 0, 0].abs().sum() > 0
    assert grad[0, 0, 2].abs().sum() > 0
    # A common perturbation of each channel's query leaves assignments unchanged.
    torch.testing.assert_close(grad.sum(2), torch.zeros_like(grad.sum(2)), atol=1e-10, rtol=0)


def make_case(device, dtype, channels=7):
    gen = torch.Generator(device=device).manual_seed(99382)
    b, h, u, p, d = 3, 2, 17, 43, 64
    def random(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=dtype)
    q = random(b, h, channels, u, d)
    k, v = random(b, h, p, d), random(b, h, p, d)
    lag = .25 * random(h, 17)
    m = torch.rand((b, channels, u), device=device, generator=gen) > .2
    e = torch.rand((b, p), device=device, generator=gen) > .15
    m[0, :, 0] = False
    m[0, 1, 0] = True  # effectively one receiver despite N > 1
    m[0, :, 1] = False
    m[0, 0, 2] = True
    e[1] = False
    e[1, 15] = True
    e[2] = False
    return (q, k, v, lag), m, e, random(*q.shape), 11


def with_vjp(operator, tensors, m, e, probe, start):
    q, k, v, lag = (x.detach().requires_grad_() for x in tensors)
    output = operator(q, k, v, m, e, lag, start)
    gradients = torch.autograd.grad(output, (q, k, v, lag), probe.to(output.dtype))
    return output.detach(), *(g.detach() for g in gradients)


def oracle(q, k, v, m, e, lag, start):
    return explicit_assignment(q, k, v, m, e, lag, start)[0]


def test_exact_tiled_vjp_with_ragged_masks_and_offset():
    tensors, m, e, probe, start = make_case("cpu", torch.float64)
    expected = with_vjp(oracle, tensors, m, e, probe, start)
    for tile in (3, 17, 64):
        def production(*inputs):
            return slot_attention(*inputs, backend="tiled", key_tile=tile)
        outputs = with_vjp(production, tensors, m, e, probe, start)
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-8)
        context, dq, dk, dv, db = outputs
        for tensor in (context, dq, dk, dv):
            assert tensor[2].count_nonzero() == 0
        assert dq[0, :, :, 0].abs().max() <= 1e-12
        assert dq[1].abs().max() <= 1e-12 and dk[1].abs().max() <= 1e-12
        assert torch.all(expected[-1].abs() > 1e-8)
        torch.testing.assert_close(db.sum(-1), torch.zeros_like(db[:, 0]), atol=1e-10, rtol=0)


def test_large_common_offset_keeps_correct_relative_mass():
    # Both channels tie on v0, with enormous common score. On v1 only channel 1 wins.
    # Subtraction from a single rounded FP32 LSE would give both channels mass 1 at v0.
    q = torch.zeros(1, 1, 2, 1, 8)
    q[..., 0] = 1
    q[:, :, 1, :, 1] = 1
    k = torch.zeros(1, 1, 2, 8)
    k[0, 0, 0, 0] = -1e20
    k[0, 0, 1, 1] = 3
    v = torch.eye(8)[:2][None, None]
    m, e = torch.ones(1, 2, 1, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    lag = torch.zeros(1, 17)
    out = slot_attention(q, k, v, m, e, lag, backend="tiled")
    expected = explicit_assignment(q.double(), k.double(), v.double(), m, e, lag.double())[0]
    torch.testing.assert_close(out.double(), expected, rtol=1e-6, atol=1e-6)


def test_vjp_finite_differences():
    gen = torch.Generator().manual_seed(111)
    shapes = ((1, 1, 3, 2, 8), (1, 1, 3, 8), (1, 1, 3, 8), (1, 17))
    args = tuple(torch.randn(shape, generator=gen, dtype=torch.double).requires_grad_() for shape in shapes)
    m = torch.tensor([[[True, True], [True, False], [False, True]]])
    e = torch.tensor([[True, True, False]])
    def f(q, k, v, lag):
        return slot_attention(q, k, v, m, e, lag, backend="tiled", key_tile=2)
    assert torch.autograd.gradcheck(f, args, fast_mode=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires actual CUDA hardware"))])
def test_no_full_affinity_or_all_tile_graphs_are_retained(device):
    # Count unique underlying storages, including tensors saved solely for VJP.
    # Test a P for which one per-channel FP16 score already dominates the
    # input/context and any two optional (channel-independent) LSE caches.
    channels, patches, dim = 17, 257, 16
    gen = torch.Generator(device=device).manual_seed(642)
    q = torch.randn(1, 1, channels, patches, dim, device=device, generator=gen, requires_grad=True)
    k, v = (torch.randn(1, 1, patches, dim, device=device, generator=gen, requires_grad=True)
            for _ in range(2))
    lag = torch.zeros(1, 17, device=device, requires_grad=True)
    m = torch.ones(1, channels, patches, dtype=torch.bool, device=device)
    e = m.any(1)
    stored = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        stored[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = slot_attention(q, k, v, m, e, lag)
    assert sum(stored.values()) < 2 * channels * patches * patches
    assert torch.isfinite(torch.autograd.grad(out.mean(), q)[0]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires actual CUDA hardware")
@pytest.mark.parametrize("native_bf16", [False, True])
def test_cuda_production_vjp_against_independent_reference(native_bf16):
    tensors, m, e, probe, start = make_case("cuda", torch.float32, channels=35)
    # The production StateLinear path returns BF16 GEMMs promoted to FP32.
    # Check both that contract and native BF16 callers against their rounded inputs.
    def operands(x):
        return x.bfloat16() if native_bf16 else x.bfloat16().float()
    q, k, v, lag = tensors
    inputs = tuple(operands(x) for x in (q, k, v)) + (lag,)
    g = operands(probe)
    expected = with_vjp(oracle, tuple(x.double() for x in inputs), m, e, g.double(), start)
    def production(*args):
        return slot_attention(*args, backend="triton")
    actual = with_vjp(production, inputs, m, e, g, start)
    for name, out, ref in zip(("output", "dq", "dk", "dv", "dlag"), actual, expected):
        error = out.double() - ref
        assert out.isfinite().all(), name
        if ref.norm() > 1e-6:
            assert error.norm() / ref.norm() <= .02, name
        else:
            assert error.abs().max() <= 1e-5, name
    context, dq, dk, dv, db = actual
    for tensor in (context, dq, dk, dv):
        assert tensor[2].count_nonzero() == 0
    assert dq[0, :, :, 0].abs().max() <= 1e-5
    assert dq[1].abs().max() <= 1e-5 and dk[1].abs().max() <= 1e-5
    for idx in range(17):
        torch.testing.assert_close(db[:, idx].double(), expected[-1][:, idx], atol=.03, rtol=.025)
