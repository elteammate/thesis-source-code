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
from metafilters.filters import TrainableFilter
from metafilters.experiments.models import CIFAR10Net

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

def get_cifar10():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_dataset = datasets.CIFAR10('data', train=True, download=True, transform=transform)
    val_dataset = datasets.CIFAR10('data', train=False, download=True, transform=transform)
    return train_dataset, val_dataset

def run_experiment(filter_path, epochs, device, eval_freq=50):
    device = torch.device(device)
    train_dataset, val_dataset = get_cifar10()
    model = CIFAR10Net().to(device)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    filt = TrainableFilter()
    if os.path.exists(filter_path):
        filt.load_state_dict(torch.load(filter_path, map_location=device))
    else:
        print(f"Warning: Checkpoint {filter_path} not found!")
    
    filt.to(device)
    filt.eval()
        
    opt = MetaOptimizer(model, {model: filt})
    criterion = nn.CrossEntropyLoss()
    
    print(f"Evaluating {filter_path} on CIFAR-10")
    
    history = {'batches': [], 'val_acc': []}
    
    total_batches = 0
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
    plt.figure(figsize=(12, 8))
    # Colormap to see progression of training slices
    cmap = plt.get_cmap('viridis')
    for idx, (name, hist) in enumerate(histories.items()):
        color = cmap(idx / float(len(histories)))
        plt.plot(hist['batches'], hist['val_acc'], label=name, color=color, linewidth=2)
        
    plt.xlabel('Batches Trained on CIFAR-10')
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
    
    histories = {}
    for chunk in range(1, 11):
        ckpt_path = f"models/filter_ckpt_chunk{chunk}.pt"
        name = f"MetaFilter (Chunk {chunk})"
        histories[name] = run_experiment(ckpt_path, args.epochs, args.device, args.eval_freq)
        
    plot_results(histories, "CIFAR-10 Accuracy of MetaFilters across Meta-Training Time", "results_checkpoints.png")
    print("Saved evaluation graph to results_checkpoints.png")

if __name__ == "__main__":
    main()
