from abc import ABC, abstractmethod
from typing import Optional, List, Type, Tuple, Dict
import os
import math

import numpy as np
from matplotlib import pyplot as plt
import torch
import torch.distributions as D
from core.new_shapes import make_new_shape
from core.schedules import *
from core.paths import GaussianConditionalProbabilityPath, LinearConditionalProbabilityPath, UniformProbabilityPath
from core.base_distributions import GaussianMixture,Gaussian,  MoonsSampleable, CirclesSampleable, UniformBox, SingleCircleSampleable
from utils.plotting import *
from core.dynamics import ConditionalVectorFieldODE, ConditionalVectorFieldSDE, LearnedVectorFieldODE
from core.simulators import EulerSimulator,EulerMaruyamaSimulator, record_every
from models.NNmodels import MLPScore , ConditionalScoreMatchingTrainer, TangentNet, TangentNetTrainer
from utils.device import get_device
device = get_device()

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--taskname", type=str, default="YJunction")
parser.add_argument("--shape", type=str, default=None)
parser.add_argument("--num-steps", type=int, default=5000)
parser.add_argument("--lambda-dir", type=float, default=1.0)
parser.add_argument("--lambda-div", type=float, default=0.0)
parser.add_argument("--lambda-orient", type=float, default=1.0)
parser.add_argument("--unit-tangent", action="store_true", help="Enforce unit norm directly on tangent vector field")
args, _ = parser.parse_known_args()
taskname = args.taskname

################################
# 初始化模型
################################
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PARAMS = {"scale": 3.0}
score_model = MLPScore(dim=2, hiddens=[64, 64, 64, 64])
state = torch.load('saved_model/' + taskname + '/score.pth', map_location=device)
score_model.load_state_dict(state)
score_model.to(device)
score_model.eval()

tangent_model = TangentNet(hiddens=[32,32,32,32])
trainer = TangentNetTrainer(tangent_model, score_model, k=5, lr=1e-3, device=device,
                 lambda_unit=1.0, lambda_orth=1.0, lambda_dir=args.lambda_dir, lambda_div=args.lambda_div,
                 unit_tangent=args.unit_tangent)

wp_pts_tensor = None
tau_tensor = None
if args.shape is not None:
    from core.waypoints import make_shape, sample_waypoints
    import torch.nn.functional as F
    shape_obj = make_shape(args.shape)
    wp_pts = sample_waypoints(shape_obj, "uniform", 1000)
    wp_pts_tensor = torch.tensor(wp_pts, dtype=torch.float32, device=device)
    diffs = torch.roll(wp_pts_tensor, -1, dims=0) - wp_pts_tensor
    tau_tensor = F.normalize(diffs, dim=-1)

################################
# 训练 tangent 网络
################################
num_steps = args.num_steps
batch_size = 512 
scale = PARAMS["scale"]
loss_total, loss_unit, loss_orth, loss_dir = [], [], [], []
for step in range(1, num_steps + 1):
    x = torch.empty(batch_size, 2).uniform_(-scale, scale).to(device)
    if wp_pts_tensor is not None:
        t_vec = torch.ones(x.size(0), 1, device=device)
        trainer.opt.zero_grad()
        loss_base, lu, lo, ld = trainer.compute_loss(x, t_vec)
        idx = torch.randint(0, wp_pts_tensor.size(0), (batch_size,), device=device)
        loss_orient = (1.0 - F.cosine_similarity(tangent_model(wp_pts_tensor[idx]), tau_tensor[idx], dim=-1)).mean()
        total_loss = loss_base + args.lambda_orient * loss_orient
        total_loss.backward()
        trainer.opt.step()
        loss = total_loss.item()
    else:
        loss, lu, lo, ld = trainer.train_step(x)
    # 记录每个 loss
    loss_total.append(loss)
    loss_unit.append(lu)
    loss_orth.append(lo)
    loss_dir.append(ld)
    if step % 100 == 0:
        print(f"[{step}] loss={loss:.4f} unit={lu:.4f} orth={lo:.4f} dir={ld:.16f}")

    # # 定期保存
    # if step % 1000 == 0:
    #     torch.save({
    #         'step': step,
    #         'trainer_state': trainer.state_dict(),  # 如果 trainer 是 nn.Module
    #         'optimizer_state': trainer.optimizer.state_dict(),  # 保存优化器
    #     }, f"checkpoint_step_{step}.pth")

tangent_model.save('saved_model/' + taskname + '/tangent.pth')
plot_losses([loss_total, loss_unit, loss_orth, loss_dir],
            taskname,
            title="Tangent Network Training Loss",
            save=True,
            smooth=True,
            method="ema",
            alpha=0.95,
            labels=["Total", "Unit", "Orthogonal", "Direction"])

################################
# 可视化tangent向量场 
################################
x_bounds = [-scale,scale]
y_bounds = [-scale,scale]
legend_size=24
markerscale=1.8
fig, ax = plt.subplots(figsize=(7,7))
plot_tangent_vector_field(tangent_model, x_bounds=x_bounds, y_bounds=y_bounds, device=device,num_grid=30, scale=1.5, ax= ax, title=None)

# # 2. 画散点
# scatter_sampleable(p_data, num_samples=1000, ax=ax, color='blue', alpha=0.5, label='$p_{data}$')

# 3. 整理图像格式
ax.set_title("Trained Tangent Vector Field for " + taskname, fontsize=16)
# ax.legend(fontsize=legend_size, markerscale=markerscale)
ax.set_xlim(x_bounds)
ax.set_ylim(y_bounds)
ax.grid(True)
os.makedirs(os.path.join('saved_figure', taskname), exist_ok=True)
plt.savefig('saved_figure/' + taskname + '/tangent.pdf', format = 'pdf', dpi=300)
plt.tight_layout()
plt.show()
