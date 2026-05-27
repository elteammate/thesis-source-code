import torch
from metafilters.filters.trainable import TrainableFilter
from metafilters.experiments.models import MNISTNet

f = TrainableFilter()
m = MNISTNet()
opt = torch.optim.Adam(f.parameters(), lr=1e-3)

param_names = [n for n, p in m.named_parameters() if p.requires_grad]

for step in range(10):
    loss = m(torch.randn(2, 1, 28, 28)).sum()
    params = []
    for n in param_names:
        parts = n.split('.')
        mod = m
        for p in parts[:-1]:
            mod = getattr(mod, p)
        params.append(getattr(mod, parts[-1]))
        
    grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
    for p, g in zip(params, grads):
        if g is not None:
            p.grad = g
        else:
            p.grad = torch.zeros_like(p)
            
    f.step(m, meta_train=True)
    
    # Check if NaN
    has_nan = False
    for p in params:
        if not torch.isfinite(p).all():
            has_nan = True
            
    if has_nan:
        print(f"Non-finite params at step {step}")
        break

print("Done")
