import torch
import torch.nn as nn
from torchvision import datasets, transforms
import argparse
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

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

def get_datasets(dataset_name):
    if dataset_name == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST('data', train=True, download=True, transform=transform)
        val_dataset = datasets.MNIST('data', train=False, download=True, transform=transform)
        model_cls = MNISTNet
    elif dataset_name == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10('data', train=True, download=True, transform=transform)
        val_dataset = datasets.CIFAR10('data', train=False, download=True, transform=transform)
        model_cls = CIFAR10Net
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR100('data', train=True, download=True, transform=transform)
        val_dataset = datasets.CIFAR100('data', train=False, download=True, transform=transform)
        model_cls = CIFAR100Net
        
    return train_dataset, val_dataset, model_cls

def run_experiment(dataset_name, optimizer_name, epochs, filter_path, device, eval_freq=100):
    device = torch.device(device)
    train_dataset, val_dataset, model_cls = get_datasets(dataset_name)
    model = model_cls().to(device)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    if optimizer_name == 'meta':
        filt = TrainableFilter()
        if filter_path and os.path.exists(filter_path):
            filt.load_state_dict(torch.load(filter_path, map_location=device))
        else:
            print("Note: Running untrained metafilter")
        filt.to(device)
        filt.eval()
    elif optimizer_name == 'adam':
        filt = AdamFilter(lr=0.001)
    else:
        filt = SGDFilter(lr=0.01)
        
    opt = MetaOptimizer(model, {model: filt})
    criterion = nn.CrossEntropyLoss()
    
    print(f"Starting {optimizer_name} on {dataset_name} (evaluating every {eval_freq} batches)")
    
    history = {'batches': [], 'val_acc': []}
    
    total_batches = 0
    # Evaluate at step 0
    val_acc = evaluate(model, val_loader, device)
    history['batches'].append(total_batches)
    history['val_acc'].append(val_acc)
    print(f"Step {total_batches}: Val Acc: {val_acc:.2f}%")
    
    for epoch in range(epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            opt.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            opt.step(meta_train=False)
            
            total_batches += 1
            if total_batches % eval_freq == 0:
                val_acc = evaluate(model, val_loader, device)
                history['batches'].append(total_batches)
                history['val_acc'].append(val_acc)
                print(f"Step {total_batches}: Val Acc: {val_acc:.2f}%")
                model.train()
                
    return history

def plot_results(histories, title, save_path):
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        plt.plot(hist['batches'], hist['val_acc'], label=name, marker='o', markersize=3)
        
    plt.xlabel('Batches Trained')
    plt.ylabel('Validation Accuracy (%)')
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-freq", type=int, default=50)
    args = parser.parse_args()
    
    print(f"Using device: {args.device}")
    
    # Run CIFAR-100 comparisons
    print("\n--- Running CIFAR-100 Experiments ---")
    cifar100_histories = {}
    
    # 1. Adam on CIFAR-100
    cifar100_histories['Adam'] = run_experiment('cifar100', 'adam', args.epochs, None, args.device, args.eval_freq)
    
    # 2. SGD on CIFAR-100
    cifar100_histories['SGD'] = run_experiment('cifar100', 'sgd', args.epochs, None, args.device, args.eval_freq)
    
    # 3. Trained MetaFilter on CIFAR-100
    cifar100_histories['MetaFilter (Trained)'] = run_experiment('cifar100', 'meta', args.epochs, "models/filter_ckpt.pt", args.device, args.eval_freq)
    
    # 4. Untrained MetaFilter on CIFAR-100
    cifar100_histories['MetaFilter (Untrained)'] = run_experiment('cifar100', 'meta', args.epochs, "invalid_path.pt", args.device, args.eval_freq)
    
    plot_results(cifar100_histories, "CIFAR-100 Validation Accuracy vs Batches Trained", "results_cifar100.png")
    print("Saved CIFAR-100 graph to results_cifar100.png")
    
    # Run CIFAR-10 comparisons
    print("\n--- Running CIFAR-10 Experiments ---")
    cifar10_histories = {}
    
    cifar10_histories['Adam'] = run_experiment('cifar10', 'adam', args.epochs, None, args.device, args.eval_freq)
    cifar10_histories['SGD'] = run_experiment('cifar10', 'sgd', args.epochs, None, args.device, args.eval_freq)
    cifar10_histories['MetaFilter (Trained)'] = run_experiment('cifar10', 'meta', args.epochs, "models/filter_ckpt.pt", args.device, args.eval_freq)
    cifar10_histories['MetaFilter (Untrained)'] = run_experiment('cifar10', 'meta', args.epochs, "invalid_path.pt", args.device, args.eval_freq)
    
    plot_results(cifar10_histories, "CIFAR-10 Validation Accuracy vs Batches Trained", "results_cifar10.png")
    print("Saved CIFAR-10 graph to results_cifar10.png")

if __name__ == "__main__":
    main()
