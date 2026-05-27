import torch
import torch.optim as optim
import torchkbnufft as tkbn
from utils import Recorder
from plotly.subplots import make_subplots

class Oscillate(optim.Optimizer):
	def __init__(self, params, lr=0.1, history_size=10, use_rmsprop=False, recorder: Recorder | None = None):
		defaults = dict(lr=lr, history_size=history_size, use_rmsprop=use_rmsprop)
		super().__init__(params, defaults)
		self.history_size = history_size
		self.use_rmsprop = use_rmsprop
		self.recorder = recorder or Recorder(white_list=[])
		
		# State initialization
		self.state['global_time'] = 0.0
		# History buffer: N x D. We'll initialize lazily or with zeros?
		# "filled with identical values on the first iteration" -> handle in step
		self.history = None 
		self.time_buffer = None
		self.history_ptr = 0
		
		# RMSProp state
		self.square_avg = None # Will be size D
		self.alpha = 0.99
		self.eps = 1e-8

		# NUFFT object (cached? creates on fly?)
		# tkbn.KbNufft is a module.
		self.nufft_ob = None

	def step(self, closure=None):
		loss = None
		if closure is not None:
			loss = closure()

		for group in self.param_groups:
			params = group['params']
			lr = group['lr']
			
			# 1. Take the gradient of all parameters as a flat 1D vector `grad`
			grads = []
			for p in params:
				if p.grad is not None:
					grads.append(p.grad.view(-1))
			
			if not grads:
				continue
				
			flat_grad = torch.cat(grads)
			D = flat_grad.numel()
			
			# Record gradient
			self.recorder.record("gradient", flat_grad)

			# 2. RMSProp normalization
			if self.use_rmsprop:
				if self.square_avg is None:
					self.square_avg = torch.zeros_like(flat_grad)
				
				self.square_avg.mul_(self.alpha).addcmul_(flat_grad, flat_grad, value=1 - self.alpha)
				avg = self.square_avg.sqrt().add_(self.eps)
				scaled_grad = flat_grad / avg
			else:
				scaled_grad = flat_grad

			self.recorder.record("scaled_gradient", scaled_grad)

			# 3. History Update
			# Initialize if needed
			if self.history is None:
				# "filled with identical values on the first iteration"
				self.history = scaled_grad.unsqueeze(0).expand(self.history_size, D).clone()
				self.time_buffer = torch.zeros(self.history_size)
				self.history_ptr = 0
			
			# Update history (rolling buffer)
			# "single pointer resetting upon overflow"
			idx = self.history_ptr % self.history_size
			self.history[idx] = scaled_grad
			self.time_buffer[idx] = self.state['global_time']
			self.history_ptr += 1

			# 4. Spectral Analysis
			# H is N x D
			H = self.history
			# M = H @ H^T (N x N)
			M = H @ H.T 
			
			# Eigen decomposition
			# M is Hermitian (symmetric since real).
			print(M)
			E, U = torch.linalg.eigh(M)
			
			# Sort decreasing
			# eigh returns ascending. Flip.
			E = E.flip(0)
			U = U.flip(1)
			
			self.recorder.record("eigenvalues", E)
			self.recorder.record("eigenvectors", U)

			# 5. Principal Directions
			# Singular values
			S = E.abs().sqrt() # protect against slight neg due to numerical error
			if self.recorder:
				self.recorder.record("singular_values", S)

			# Directions p and q
			# p = H^T @ u1. (D x 1) < (D x N) @ (N x 1)
			# u1 is first column of U
			u1 = U[:, 0]
			u2 = U[:, 1] if self.history_size > 1 else torch.zeros_like(u1)
			
			# Scale by singular value?
			# User instructions 1: "Let `p` be the first right singular vector scaled by first eigenvalue" -> CORRECTED to "singular value"
			# User instructions 2: "`p` be the first right singular vector scaled by first singular value... p = H^T u_1"
			# Wait. SVD: H = U_svd S_svd V_svd^T.
			# HH^T = U_svd S_svd^2 U_svd^T.
			# So `U` here (eigenvectors of HH^T) corresponds to U_svd (Left singular vectors of H).
			# The prompt says "`p` be the first RIGHT singular vector".
			# Right singular vectors are V_svd.
			# V_svd = H^T U_svd S_svd^-1.
			# So `p` (as V_svd scaled by S) = H^T U_svd.
			# So `p = H.T @ u1` is indeed `V_svd[:,0] * S[0]`.
			# So my derivation in the plan is correct.
			
			p = H.T @ u1
			q = H.T @ u2
			
			self.recorder.record("p", p)
			self.recorder.record("q", q)

			# 6. Projections (Time Series)
			# Project history onto p and q.
			# TS_p = H @ p?
			# p is D-dim. H is N x D. Result N-dim.
			# Wait. p = H^T u1.
			# TS_p = H @ H^T u1.
			# This is M @ u1 = E[0] * u1.
			# So TS_p is just the eigenvector scaled by eigenvalue.
			# "Project all H onto P and Q".
			# If p is a direction in parameter space, then "Project H onto p" usually means (H . p) / |p|^2 * p?
			# Or just dot product? "denote resulting dot products as `H @ p`".
			# Yes, H @ p.
			ts_p = H @ p
			ts_q = H @ q

			# 7. NUFFT
			# "Take NUFFT of those two time series as a function of time."
			# Time: self.time_buffer.
			# Signal: ts_p, ts_q.
			if self.nufft_ob is None:
				self.nufft_ob = tkbn.KbNufft(im_size=(self.history_size,))
			
			# TorchKbNufft expects:
			# x: (batch, complex) or (complex).
			# omega: (ndim, length). Timestamps scaled to [-pi, pi]?
			# Usually NUFFT needs normalized freq.
			# I will just pass time as omega. KbNufft expects omega in [-pi, pi] usually for "grid" based?
			# Wait, KbNufft is for MRI usually (k-space).
			# "im_size" arg suggests it maps from "image" to "k-space" or vice versa.
			# Forward NUFFT: image -> k-space samples at omega.
			# Adjoint NUFFT: k-space samples -> image.
			# Here we have "time series" (image?) and want frequency (k-space?) or vice versa?
			# "Take NUFFT of those two time series".
			# Let's assume we want spectrum.
			# So input is "image" (time series), output is "k-space" (freq)?
			# But NUFFT usually takes non-uniform *samples* to uniform grid, or uniform grid to non-uniform *samples*.
			# Variable `time_buffer` is non-uniform (technically uniform steps but maybe not? "Advance time by learning rate". If LR is constant...)
			# The prompt says "Advance time by learning rate (note that yes, you advance time by constant. This is going to change later so you must still use NUFFT)."
			# So times are non-uniform in general principle.
			# So we have (value, time) pairs.
			# We want spectrum?
			# If we want spectrum, we want to go FROM non-uniform time TO uniform frequency?
			# That is "Adjoint NUFFT" type operation? (Non-uniform samples -> Grid).
			# Or Forward?
			# KbNufft class: `forward(image, omega)`. Uses omega to sample from image.
			# If `image` is on grid, and `omega` are query points.
			# Here `time_series` is ON the time points `time_buffer`.
			# So we have values at non-uniform points.
			# We want Uniform spectrum?
			# That is the "Adjoint" problem (gridding).
			# `adj_nufft_ob = tkbn.KbNufftAdjoint(...)`.
			# `spectrum = adj_nufft_ob(data, omega)`.
			# Data: (1, 1, N) complex?
			# Omega: (1, N).
			# Need to normalize omega? Usually needs to be in range [-pi, pi] or similar?
			# I'll just scale time buffer to [-pi, pi] roughly? Or just pass it?
			# If time grows indefinitely, it will go out of bounds.
			# I'll normalize time buffer relative to current window: (time - time.mean()) / (time.std() + eps) * pi? Or just modulo 2pi?
			# "Nufft of those two time series as a function of time".
			# I will assume standard usage: `adj` with simple scaling.
			
			# Just instantiation:
			adj_nufft = tkbn.KbNufftAdjoint(im_size=(self.history_size,)) # Size of output grid (spectrum size)
			
			# Prepare data
			# time_buffer is (N). Omega needs (1, N).
			# Normalize to [-pi, pi].
			t = self.time_buffer
			if t.max() != t.min():
				# Map min-max to -pi to pi?
				omega = (t - t.min()) / (t.max() - t.min() + 1e-9) * 2 * 3.14159 - 3.14159
			else:
				omega = torch.zeros_like(t)
			omega = omega.unsqueeze(0)
			
			# Data needs to be complex (Batch, 1, Length)?
			data_p = ts_p.view(1, 1, -1).to(torch.complex64)
			data_q = ts_q.view(1, 1, -1).to(torch.complex64)
			
			# Compute
			res_p = adj_nufft(data_p, omega)
			res_q = adj_nufft(data_q, omega)
			
			self.recorder.record("NUFFT_results", torch.stack([res_p.abs().view(-1), res_q.abs().view(-1)]))

			# 8. Step
			# "Take a step in the direction of `p` times learning rate".
			# params -= lr * p
			
			# Need to distribute p back to params
			# p is flat D-dim.
			offset = 0
			for p_param in params:
				 numel = p_param.numel()
				 g_part = p[offset:offset+numel].view_as(p_param)
				 p_param.data.sub_(g_part, alpha=lr) # Steepest descent style
				 offset += numel

			# Advance time
			self.state['global_time'] += lr
			
			self.recorder.record("learning_rate", torch.tensor(lr))
			self.recorder.record("step", torch.tensor(self.state['global_time']))

		return loss

######################

import numpy as np
import torch
import plotly.graph_objects as go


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
	theta = torch.tensor([1.5, 1.5], requires_grad=True)
	
	recorder = Recorder()
	opt = Oscillate([theta], lr=lr, history_size=history_size, recorder=recorder)
	
	for i in range(steps):
		opt.zero_grad()
		# Re-create graph
		x, y = theta[0], theta[1]
		loss = func(x, y)

		# Record state before update
		recorder.record("params", theta.clone().detach())
		recorder.record("loss", loss.clone().detach())

		loss.backward()

		# Add noise if requested
		if noise_std > 0:
			with torch.no_grad():
				theta.grad += torch.randn_like(theta.grad) * noise_std

		opt.step()
		recorder.step()

	return recorder

def visualize(recorder, name, func):
	# Extract data from recorder
	history = recorder.history
	
	# Helper to extract a list of values for a key
	def get_list(key):
		return [step[key][0].numpy() if key in step else None for step in history]
	
	# Helper to extract a list of tensors (for p/q/gradients)
	def get_tensor_list(key):
		return [step[key][0] if key in step else None for step in history]

	path_x = [p[0].item() for p in get_tensor_list('params') if p is not None]
	path_y = [p[1].item() for p in get_tensor_list('params') if p is not None]
	path_z = [l.item() for l in get_tensor_list('loss') if l is not None]
	
	# Gradients (scaled and unscaled)
	grads = get_tensor_list('gradient')
	scaled_grads = get_tensor_list('scaled_gradient')
	
	gx = [g[0].item() for g in grads if g is not None]
	gy = [g[1].item() for g in grads if g is not None]
	
	sgx = [g[0].item() for g in scaled_grads if g is not None]
	sgy = [g[1].item() for g in scaled_grads if g is not None]
	
	# P and Q vectors (last step)
	# p and q are recorded in step, which happens AFTER params are recorded in loop?
	# In loop: record params -> backward -> step (records p,q) -> recorder.step
	# So params[i] matches p[i], q[i].
	
	last_idx = -1
	p_vec = None
	q_vec = None
	
	# Find last valid p and q
	p_list = get_tensor_list('p')
	q_list = get_tensor_list('q')
	
	if p_list and p_list[-1] is not None:
		p_vec = p_list[-1]
	if q_list and q_list[-1] is not None:
		q_vec = q_list[-1]
		
	# NUFFT results (last step)
	nufft_res = None
	nufft_list = get_tensor_list('NUFFT_results')
	if nufft_list and nufft_list[-1] is not None:
		nufft_res = nufft_list[-1] # shape (2, N) I think? stack of res_p, res_q
	
	# Create Layout
	# Row 1: 3D Plot (Col 1), Unscaled Grad (Col 2), Scaled Grad (Col 3)
	# Row 2: 3D Plot (Col 1), NUFFT p (Col 2), NUFFT q (Col 3)
	# 3D plot needs to span Row 1 and 2 of Col 1.
	
	fig = make_subplots(
		rows=2, cols=3,
		specs=[
			[{"rowspan": 2, "type": "scene"}, {"type": "xy"}, {"type": "xy"}],
			[None, {"type": "xy"}, {"type": "xy"}]
		],
		subplot_titles=("Trajectory", "Unscaled Gradients", "Scaled Gradients", "NUFFT (p)", "NUFFT (q)"),
		column_widths=[0.5, 0.25, 0.25]
	)
	
	# 1. 3D Landscape Trajectory
	# Create grid for surface
	r = 2.0
	x_grid = np.linspace(-r, r, 100)
	y_grid = np.linspace(-r, r, 100)
	X, Y = np.meshgrid(x_grid, y_grid)
	Xt = torch.from_numpy(X)
	Yt = torch.from_numpy(Y)
	Zt = func(Xt, Yt)
	Z = Zt.numpy()
	
	fig.add_trace(
		go.Surface(z=Z, x=X, y=Y, opacity=0.8, name='Landscape', showscale=False),
		row=1, col=1
	)
	
	fig.add_trace(
		go.Scatter3d(
			x=path_x, y=path_y, z=path_z,
			mode='lines+markers',
			marker=dict(size=4, color=list(range(len(path_x))), colorscale='RdYlGn'),
			line=dict(color=list(range(len(path_x))), colorscale='RdYlGn', width=5),
			name='Trajectory'
		),
		row=1, col=1
	)
	
	# 2. Unscaled Gradients
	fig.add_trace(
		go.Scatter(x=gx, y=gy, mode='markers', name='Gradient', marker=dict(color='blue')),
		row=1, col=2
	)
	
	# Add p and q vectors to Unscaled Gradient plot (centered at 0,0 or last gradient?)
	# Prompt: "On it, also draw directions of p and q".
	# I'll draw them from the origin or mean? Origin is standard for direction vectors.
	if p_vec is not None:
		fig.add_trace(
			go.Scatter(x=[0, p_vec[0].item()], y=[0, p_vec[1].item()], mode='lines+markers', name='p', line=dict(color='red', width=3)),
			row=1, col=2
		)
	if q_vec is not None:
		fig.add_trace(
			go.Scatter(x=[0, q_vec[0].item()], y=[0, q_vec[1].item()], mode='lines+markers', name='q', line=dict(color='green', width=3)),
			row=1, col=2
		)
		
	# 3. Scaled Gradients
	fig.add_trace(
		go.Scatter(x=sgx, y=sgy, mode='markers', name='Scaled Gradient', marker=dict(color='purple')),
		row=1, col=3
	)
	# Add p and q to scaled gradient too?
	if p_vec is not None:
		fig.add_trace(
			go.Scatter(x=[0, p_vec[0].item()], y=[0, p_vec[1].item()], mode='lines+markers', name='p', line=dict(color='red', width=3, dash='dot'), showlegend=False),
			row=1, col=3
		)
	if q_vec is not None:
		fig.add_trace(
			go.Scatter(x=[0, q_vec[0].item()], y=[0, q_vec[1].item()], mode='lines+markers', name='q', line=dict(color='green', width=3, dash='dot'), showlegend=False),
			row=1, col=3
		)

	# 4. NUFFT Results
	if nufft_res is not None:
		# nufft_res is stack([res_p.abs(), res_q.abs()])
		# res_p is likely frequency magnitude.
		freq_p = nufft_res[0].numpy()
		freq_q = nufft_res[1].numpy()
		
		# X-axis? Just index/bin number?
		x_freq = np.arange(len(freq_p))
		
		fig.add_trace(
			go.Scatter(x=x_freq, y=freq_p, mode='lines', name='NUFFT(p)', line=dict(color='red')),
			row=2, col=2
		)
		
		fig.add_trace(
			go.Scatter(x=x_freq, y=freq_q, mode='lines', name='NUFFT(q)', line=dict(color='green')),
			row=2, col=3
		)

	fig.update_layout(title=f"Oscillate Optimizer Analysis: {name}", height=900, width=1400)
	
	# Determine filename safely
	filename = f"results/{name.replace(' ', '_').lower()}.html"
	import os
	os.makedirs("results", exist_ok=True)
	fig.write_html(filename)
	print(f"Saved visualization to {filename}")


landscapes = [
	("Quadratic Bowl", quadratic, 0.0),
	("Saddle Point", saddle, 0.0),
	("Noisy Quadratic Bowl", quadratic, 0.5),
	("Noisy Saddle Point", saddle, 0.5),
	("Negative Gaussian", neg_gaussian, 0.0),
]

for name, func, noise in landscapes:
	recorder = run_optimizer(name, func, steps=50, lr=0.1, history_size=10, noise_std=noise)
	visualize(recorder, name, func)
