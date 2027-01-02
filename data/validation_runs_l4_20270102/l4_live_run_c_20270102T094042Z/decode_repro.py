import torch
torch.manual_seed(0)
x = torch.randn(1, 1536, device="cuda", dtype=torch.bfloat16)
w = torch.randn(1536, 8960, device="cuda", dtype=torch.bfloat16)
for _ in range(10):
    y = x @ w
torch.cuda.synchronize()
print("decode_repro ok:", tuple(y.shape))
