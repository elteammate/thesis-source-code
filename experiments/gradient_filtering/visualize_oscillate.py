
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from oscillate import Oscillate
from utils import Recorder
import os

# Definition of landscapes
def quadratic(x, y):
    return x**2 + y**2

def saddle(x, y):
    return x**2 - y**2 + 0.001 * (x**2 + y**2)**2

def noisy_wrapper(func, noise_std=0.1):
    def wrapper(x, y):
        # Noise added during gradient step in loop, or to value?
        # Prompt: "A noisy quadratic bowl". "A noisy saddle point".
        # If I add noise to value, gradient is noisy if I use autograd on it?
        # If I use `torch.randn` inside the function, autograd works but derivative of randn is 0.
        # So "noisy bowl" usually means intrinsic noise.
        # Best simulation: compute exact loss, backward(), then add noise to p.grad.
        return func(x, y)
    return wrapper

def neg_gaussian(x, y):
    return -torch.exp(-(x**2 + y**2))

def run_optimizer(name, func, steps=100, lr=0.1, history_size=10, noise_std=0.0):
    start_pos = torch.tensor([1.5, 1.5], requires_grad=True)
    
    recorder = Recorder()
    opt = Oscillate([start_pos], lr=lr, history_size=history_size, recorder=recorder)
    
    path_x = []
    path_y = []
    path_z = []
    
    for i in range(steps):
        opt.zero_grad()
        # Re-create graph
        x, y = start_pos[0], start_pos[1]
        loss = func(x, y)
        loss.backward()
        
        # Add noise if requested
        if noise_std > 0:
            with torch.no_grad():
                start_pos.grad += torch.randn_like(start_pos.grad) * noise_std
        
        opt.step()
        
        path_x.append(start_pos[0].item())
        path_y.append(start_pos[1].item())
        path_z.append(loss.item())
        
    return path_x, path_y, path_z

def plot_landscape(name, func, path_x, path_y, path_z):
    # Create grid
    r = 2.0
    x_grid = np.linspace(-r, r, 100)
    y_grid = np.linspace(-r, r, 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    # Eval func on grid
    # Convert to torch
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)
    Zt = func(Xt, Yt)
    Z = Zt.numpy()
    
    fig = go.Figure(data=[
        go.Surface(z=Z, x=X, y=Y, opacity=0.8, name='Landscape'),
        go.Scatter3d(x=path_x, y=path_y, z=path_z, mode='lines+markers', 
                     marker=dict(size=4, color='red'), line=dict(color='red', width=5), name='Trajectory')
    ])
    
    fig.update_layout(title=f"Oscillate Optimizer on {name}", autosize=False, width=800, height=800)
    return fig

def main():
    landscapes = [
        ("Quadratic Bowl", quadratic, 0.0),
        ("Saddle Point", saddle, 0.0),
        ("Noisy Quadratic Bowl", quadratic, 0.5), # High noise to verify
        ("Noisy Saddle Point", saddle, 0.5),
        ("Negative Gaussian", neg_gaussian, 0.0),
    ]
    
    os.makedirs("results", exist_ok=True)
    
    for name, func, noise in landscapes:
        print(f"Running {name}...")
        px, py, pz = run_optimizer(name, func, steps=50, lr=0.1, history_size=10, noise_std=noise)
        fig = plot_landscape(name, func, px, py, pz)
        filename = f"results/{name.replace(' ', '_').lower()}.html"
        fig.write_html(filename)
        print(f"Saved {filename}")

if __name__ == "__main__":
    main()
