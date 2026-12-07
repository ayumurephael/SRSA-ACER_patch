import pytest
import torch
from shifted_attention.acer_qualification import case


def test_offset_vjp_and_empty_support():
    torch.manual_seed(31)
    case(torch.device("cpu"),torch.float64,"tiled",2,17,23,8,8,3,False)
    case(torch.device("cpu"),torch.float64,"tiled",1,5,11,8,8,6,True)
    case(torch.device("cpu"),torch.float64,"tiled",2,5,11,8,8,1,singleton=True)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires actual CUDA hardware")
def test_cuda_signed_lag_vjp():
    torch.manual_seed(31)
    case(torch.device("cuda"),torch.float32,"triton",3,33,61,64,8,14,False)
