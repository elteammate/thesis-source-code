import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import argparse
import os

from metafilters.optimizer import MetaOptimizer
from metafilters.filters import TrainableFilter
from metafilters.experiments.models import MNISTNet, CIFAR10Net

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mnist")
    parser.add_argument("--unroll-steps", type=int, default=20)
    parser.add_argument("--meta-epochs", type=int, default=50)
    parser.add_argument("--meta-lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", type=str, default="models/filter.pt")
    parser.add_argument("--num-checkpoints", type=int, default=10)
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    if args.dataset == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset = datasets.MNIST('data', train=True, download=True, transform=transform)
        model_cls = MNISTNet
    else:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        dataset = datasets.CIFAR10('data', train=True, download=True, transform=transform)
        model_cls = CIFAR10Net
        
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True, drop_last=True)
    
    total_meta_steps = args.meta_epochs * (len(dataloader) // args.unroll_steps)
    checkpoint_interval = max(1, total_meta_steps // args.num_checkpoints)
    global_step = 0
    checkpoint_idx = 1
    
    trainable_filter = TrainableFilter()
    trainable_filter.to(device)
    trainable_filter.train()
    
    # Using AdamW with weight decay for stronger filter regularization to prevent overfitting to MNIST
    meta_optimizer = optim.AdamW(trainable_filter.parameters(), lr=args.meta_lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    os.makedirs(os.path.dirname(args.save_path) or '.', exist_ok=True)
    
    for epoch in range(args.meta_epochs):
        data_iter = iter(dataloader)
        
        # New model initialization per epoch
        model = model_cls().to(device)
        model.train()
        
        opt = MetaOptimizer(model, {model: trainable_filter})
        trainable_filter.reset()
        
        # Determine param names that require gradient
        param_names = [n for n, p in model.named_parameters() if p.requires_grad]
        
        epoch_loss = 0.0
        steps = 0
        
        while True:
            try:
                meta_loss = 0.0
                for step in range(args.unroll_steps):
                    try:
                        data, target = next(data_iter)
                    except StopIteration:
                        break
                        
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    loss = criterion(output, target)
                    meta_loss = meta_loss + loss
                    
                    # Fetch current parameters
                    params = []
                    for n in param_names:
                        parts = n.split('.')
                        m = model
                        for p in parts[:-1]:
                            m = getattr(m, p)
                        params.append(getattr(m, parts[-1]))
                        
                    if not params:
                        break
                        
                    grads = torch.autograd.grad(loss, params, create_graph=True)
                    for p, g in zip(params, grads):
                        if g is not None:
                            p.grad = g
                    
                    # Clip inner gradients to prevent catastrophic divergence
                    nn.utils.clip_grad_norm_(params, 1.0)

                    opt.step(meta_train=True)
                
                if isinstance(meta_loss, float) and meta_loss == 0.0:
                    break
                    
                meta_optimizer.zero_grad()
                meta_loss.backward()
                nn.utils.clip_grad_norm_(trainable_filter.parameters(), 1.0)
                meta_optimizer.step()
                
                # Truncate BPTT for filter internal temporal structures
                opt.detach_state()
                
                # Detach the model parameters to truncate BPTT
                for n in param_names:
                    parts = n.split('.')
                    m = model
                    for p in parts[:-1]:
                        m = getattr(m, p)
                    old_t = getattr(m, parts[-1])
                    new_t = old_t.detach()
                    new_t.requires_grad = True
                    setattr(m, parts[-1], new_t)
                    
                epoch_loss += meta_loss.item()
                steps += 1
                global_step += 1
                
                # Save checkpoint
                if global_step % checkpoint_interval == 0 and checkpoint_idx <= args.num_checkpoints:
                    base, ext = os.path.splitext(args.save_path)
                    ckpt_path = f"{base}_chunk{checkpoint_idx}{ext}"
                    torch.save(trainable_filter.state_dict(), ckpt_path)
                    checkpoint_idx += 1
                
            except StopIteration:
                break
                
        print(f"Epoch {epoch} | Meta Loss: {epoch_loss / max(1, steps):.4f}")
        torch.save(trainable_filter.state_dict(), args.save_path)
        
if __name__ == "__main__":
    main()
