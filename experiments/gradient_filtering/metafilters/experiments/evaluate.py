import torch
import torch.nn as nn
from torchvision import datasets, transforms
import argparse
import time

from metafilters.optimizer import MetaOptimizer
from metafilters.filters import TrainableFilter, AdamFilter, SGDFilter
from metafilters.experiments.models import CIFAR10Net, CIFAR100Net, MNISTNet

def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return 100 * correct / total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["mnist", "cifar10", "cifar100"])
    parser.add_argument("--optimizer", type=str, default="meta", choices=["meta", "adam", "sgd"])
    parser.add_argument("--filter-path", type=str, default="models/filter.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    if args.dataset == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST('data', train=True, download=True, transform=transform)
        val_dataset = datasets.MNIST('data', train=False, download=True, transform=transform)
        model = MNISTNet().to(device)
    elif args.dataset == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10('data', train=True, download=True, transform=transform)
        val_dataset = datasets.CIFAR10('data', train=False, download=True, transform=transform)
        model = CIFAR10Net().to(device)
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR100('data', train=True, download=True, transform=transform)
        val_dataset = datasets.CIFAR100('data', train=False, download=True, transform=transform)
        model = CIFAR100Net().to(device)
        
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    if args.optimizer == 'meta':
        filt = TrainableFilter()
        filt.load_state_dict(torch.load(args.filter_path, map_location=device))
        filt.to(device)
        filt.eval()
    elif args.optimizer == 'adam':
        filt = AdamFilter(lr=0.001)
    else:
        filt = SGDFilter(lr=0.01)
        
    opt = MetaOptimizer(model, {model: filt})
    criterion = nn.CrossEntropyLoss()
    
    print(f"Starting evaluation of {args.optimizer} on {args.dataset}")
    # Run the standard training loop
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            opt.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            opt.step(meta_train=False)
            train_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch} Batch {batch_idx}: Loss = {loss.item():.4f}")
                
        val_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch} finished in {elapsed:.1f}s | Train Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")

if __name__ == "__main__":
    main()
