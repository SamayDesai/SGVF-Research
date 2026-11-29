from abc import ABC, abstractmethod
from typing import Optional, List, Type, Tuple, Dict
from core.schedules import Alpha, Beta
import torch
import torch.distributions as D
from tqdm import tqdm
import torch.nn.functional as F
from utils.device import get_device
device = get_device()

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def build_mlp(dims: List[int], activation: Type[torch.nn.Module] = torch.nn.SiLU):
        mlp = []
        for idx in range(len(dims) - 1):
            mlp.append(torch.nn.Linear(dims[idx], dims[idx + 1]))
            if idx < len(dims) - 2:
                mlp.append(activation())
        return torch.nn.Sequential(*mlp)

class MLPVectorField(torch.nn.Module):
    """
    MLP-parameterization of the learned vector field u_t^theta(x)
    """
    def __init__(self, dim: int, hiddens: List[int]):
        super().__init__()
        self.dim = dim
        self.net = build_mlp([dim + 1] + hiddens + [dim])

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        """
        Args:
        - x: (bs, dim)
        Returns:
        - u_t^theta(x): (bs, dim)
        """
        
        xt = torch.cat([x,t], dim=-1)
        return self.net(xt)        
    
    def save(self, path: str):
        torch.save(self.state_dict(), path)

    def load(self, path: str):
        self.load_state_dict(torch.load(path))
    
class MLPScore(torch.nn.Module):
    """
    MLP-parameterization of the learned score field
    """
    def __init__(self, dim: int, hiddens: List[int]):
        super().__init__()
        self.dim = dim
        self.net = build_mlp([dim + 1] + hiddens + [dim])

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        """
        Args:
        - x: (bs, dim)
        Returns:
        - s_t^theta(x): (bs, dim)
        """
        xt = torch.cat([x,t], dim=-1)
        return self.net(xt)        
    
    def save(self, path: str):
        torch.save(self.state_dict(), path)

    def load(self, path: str):
        self.load_state_dict(torch.load(path))
    
class ScoreFromVectorField(torch.nn.Module):
    """
    Parameterization of score via learned vector field (for the special case of a Gaussian conditional probability path)
    """
    def __init__(self, vector_field: MLPVectorField, alpha: Alpha, beta: Beta):
        super().__init__()
        self.vector_field = vector_field
        self.alpha = alpha
        self.beta = beta

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        """
        Args:
        - x: (bs, dim)
        Returns:
        - score: (bs, dim)
        """
        alpha_t = self.alpha(t)               # (bs, 1)
        alpha_dt = self.alpha.dt(t)           # (bs, 1)
        beta_t = self.beta(t)                 # (bs, 1)
        beta_dt = self.beta.dt(t)             # (bs, 1)

        numerator = alpha_t * self.vector_field(x, t) - alpha_dt * x  # (bs, dim)
        denominator = beta_t ** 2 * alpha_dt - alpha_t * beta_t * beta_dt  # (bs, 1)
        denominator = torch.clamp(denominator, min=1e-8)

        score = numerator / denominator  # (bs, dim), broadcasting along dim
        return score

class TangentNet(torch.nn.Module):
    def __init__(self, hiddens: List[int], activation: Type[torch.nn.Module] = torch.nn.SiLU):
        super().__init__()
        self.hiddens = hiddens
        self.activation = activation
        # 输入是2D坐标，输出是2D向量
        self.net = build_mlp([2] + hiddens + [2], activation=activation)

    def forward(self, x):
        """
        x: (N, 2) 输入位置
        输出: (N, 2) 切向向量 v_phi(x)
        """
        return self.net(x)

    def save(self, path: str):
        torch.save({
            'state_dict': self.state_dict(),
            'hiddens': self.hiddens,
            'activation': self.activation.__name__  # 存成字符串方便复现
        }, path)

    @classmethod
    def load(cls, path: str, map_location=None):
        checkpoint = torch.load(path, map_location=map_location)
        # 根据存的 activation 名称反射出类
        act_cls = getattr(torch.nn, checkpoint.get('activation', 'SiLU'))
        #model = cls(hiddens=checkpoint['hiddens'], activation=act_cls)
        hiddens = checkpoint.get('hiddens')
        if hiddens is None:
            hiddens = [checkpoint['hidden']] * 2
        model = cls(hiddens=hiddens, activation=act_cls)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return model

    
################### Trainer ################
from core.paths import ConditionalProbabilityPath

class Trainer(ABC):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    @abstractmethod
    def get_train_loss(self, **kwargs) -> torch.Tensor:
        pass

    def get_optimizer(self, lr: float):
        return torch.optim.Adam(self.model.parameters(), lr=lr)

    def train(self, num_epochs: int, device: torch.device, lr: float = 1e-3, **kwargs) -> torch.Tensor:
        # Start
        self.model.to(device)
        opt = self.get_optimizer(lr)
        self.model.train()
        losses = []
        # Train loop
        pbar = tqdm(enumerate(range(num_epochs)))
        for idx, epoch in pbar:
            opt.zero_grad()
            loss = self.get_train_loss(**kwargs)
            loss.backward()
            opt.step()
            pbar.set_description(f'Epoch {idx}, loss: {loss.item()}')
            losses.append(loss.item())
        # Finish
        self.model.eval()
        return losses

class ConditionalFlowMatchingTrainer(Trainer):
    def __init__(self, path: ConditionalProbabilityPath, model: MLPVectorField, **kwargs):
        super().__init__(model, **kwargs)
        self.path = path

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        device = next(self.model.parameters()).device

        z = self.path.p_data.sample(batch_size).to(device)
        t = torch.rand(batch_size, 1, device=device)
        x = self.path.sample_conditional_path(z, t).to(device)

        u = self.model.forward(x, t)
        ur = self.path.conditional_vector_field(x, z, t)

        loss = torch.mean(torch.sum((u - ur) ** 2, dim=1))
        return loss
    
class ConditionalScoreMatchingTrainer(Trainer):
    def __init__(self, path: ConditionalProbabilityPath, model: MLPScore, **kwargs):
        super().__init__(model, **kwargs)
        self.path = path

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        device = next(self.model.parameters()).device

        z = self.path.p_data.sample(batch_size).to(device)
        t = torch.rand(batch_size, 1, device=device)
        x = self.path.sample_conditional_path(z, t).to(device)

        u = self.model.forward(x, t)
        ur = self.path.conditional_score(x, z, t)

        loss = torch.mean(torch.sum((u - ur) ** 2, dim=1))
        return loss

class TangentNetTrainer:
    def __init__(self, tangent_net, score_model, k=5, lr=1e-3, device='cpu',
                 lambda_unit=1.0, lambda_orth=1.0, lambda_dir=1.0, lambda_div=0.0,
                 unit_tangent=False):
        self.tangent_net = tangent_net.to(device)
        self.score_model = score_model.to(device)
        self.opt = torch.optim.Adam(self.tangent_net.parameters(), lr=lr)
        self.device = device
        self.k = k
        self.lambda_unit = lambda_unit
        self.lambda_orth = lambda_orth
        self.lambda_dir = lambda_dir
        self.lambda_div = lambda_div
        self.unit_tangent = unit_tangent

    def preprocess_score_field(self, s_theta):
        """
        缩放 score 场向量到可视化大小
        """
        norms = torch.norm(s_theta, dim=1, keepdim=True) + 1e-8
        sc = torch.tanh(0.3 * norms)
        return s_theta / norms * sc

    # def compute_directional_consistency_loss(self, points: torch.Tensor, vectors: torch.Tensor):
    #     """
    #     k近邻方向一致性
    #     """
    #     unit_vecs = F.normalize(vectors, dim=1)
    #     dists = torch.cdist(points, points)
    #     knn_indices = dists.topk(k=self.k + 1, largest=False).indices[:, 1:]
    #     neighbors = unit_vecs[knn_indices]
    #     center = unit_vecs.unsqueeze(1)
    #     cos_sim = F.cosine_similarity(center, neighbors, dim=-1)
    #     loss = 1 - cos_sim.mean()
    #     return loss
    def compute_directional_consistency_loss(self, points: torch.Tensor, vectors: torch.Tensor, 
                                         k=10, noise_std=0.1, lambda_div=1.0):
        """
        对每个点，在其附近加噪声生成 k 个邻居点，计算方向一致性 + 梯度约束（抑制源/汇）。
        Vectorized version for faster training.

        points: (N, 2)
        vectors: (N, 2)
        k: 每个点生成的邻居点数量
        noise_std: 邻居噪声标准差
        lambda_div: 梯度约束权重
        """
        N = points.shape[0]
        device = points.device

        # 1️⃣ 单位向量化
        unit_vecs = F.normalize(vectors, dim=1)  # (N, 2)

        # 2️⃣ 为每个点生成 k 个邻居 (N, k, 2)
        neighbor_points = points.unsqueeze(1) + torch.randn(N, k, 2, device=device) * noise_std

        # 3️⃣ 邻居处向量
        neighbors_vecs = self.tangent_net(neighbor_points.view(-1, 2)).view(N, k, -1)
        neighbors_vecs = F.normalize(neighbors_vecs, dim=-1)

        # 4️⃣ 方向一致性损失
        cos_sim = F.cosine_similarity(unit_vecs.unsqueeze(1), neighbors_vecs, dim=-1)
        loss_dir = 1 - cos_sim.mean()

        # 5️⃣ 梯度约束（抑制源/汇）
        delta_pos = neighbor_points - points.unsqueeze(1)       # (N, k, 2)
        delta_vec = neighbors_vecs - unit_vecs.unsqueeze(1)     # (N, k, 2)
        # 有源/有汇 → 散度不为0，使用有限差分估计散度
        div_est = (delta_vec * delta_pos).sum(-1) / (delta_pos.norm(dim=-1)**2 + 1e-8)  # (N, k)
        loss_div = (div_est**2).mean()

        # 6️⃣ 总损失
        loss = loss_dir + lambda_div * loss_div

        return loss

    
    def compute_divergence(self, x, m_field):
        """
        x: (N, 2)
        m_field: (N, 2)
        Returns approximate divergence at sampled points
        """
        # 简单 finite difference，N个点与k近邻
        dists = torch.cdist(x, x)
        knn_idx = dists.topk(k=self.k+1, largest=False).indices[:, 1:]  # 排除自己
        neighbor_pos = x[knn_idx]      # (N, k, 2)
        neighbor_vec = m_field[knn_idx] # (N, k, 2)
        diff_pos = neighbor_pos - x.unsqueeze(1)      # (N, k, 2)
        diff_vec = neighbor_vec - m_field.unsqueeze(1) # (N, k, 2)
        # div ~ sum_i (delta v / delta x)
        div_est = (diff_vec * diff_pos).sum(-1) / (diff_pos.norm(dim=-1)+1e-8)  # (N, k)
        return div_est.mean(dim=1)  # (N,)

    def compute_loss(self, x, t):
        # 1️⃣ score 场
        s_theta = self.score_model(x, t)
        s_theta = -self.preprocess_score_field(s_theta)

        # 2️⃣ tangent 场
        v_phi = self.tangent_net(x)

        # 3️⃣ 混合向量场
        m_field = s_theta + v_phi

        # 4️⃣ 单位长度约束
        if self.unit_tangent:
            v_norm = torch.norm(v_phi, dim=1) + 1e-8
            loss_unit = ((v_norm - 1.0) ** 2).mean()
        else:
            m_norm = torch.norm(m_field, dim=1) + 1e-8
            loss_unit = ((m_norm - 1.0) ** 2).mean()

        # 5️⃣ 正交约束
        s_norm = F.normalize(s_theta, dim=1)
        v_norm = F.normalize(v_phi, dim=1)
        loss_orth = (torch.sum(s_norm * v_norm, dim=1) ** 2).mean()

        # 6️⃣ 方向一致性
        loss_dir = self.compute_directional_consistency_loss(x, v_phi, lambda_div=self.lambda_div)
    
        # 7️⃣ 总损失
        total_loss = (self.lambda_unit * loss_unit +
              self.lambda_orth * loss_orth +
              self.lambda_dir * loss_dir )

        return total_loss, loss_unit.item(), loss_orth.item(), loss_dir.item()

    def train_step(self, x):
        t = torch.ones(x.size(0), 1, device=self.device)
        self.opt.zero_grad()
        loss, lu, lo, ld = self.compute_loss(x, t)
        loss.backward()
        self.opt.step()
        return loss.item(), lu, lo, ld



# class TangentNetTrainer(Trainer):
#     """
#     训练 TangentNet 的 Trainer，通过引导其学习局部向量场中的方向一致性结构。
#     """
#     def __init__(
#         self,
#         score_model: MLPScore,
#         tangent_model: TangentNet,
#         k: int = 5,
#         scale: float = 3.0,
#         lambda_unit: float = 1.0,
#         lambda_orth: float = 1.0,
#         lambda_dir: float = 1.0,
#         **kwargs
#     ):
#         """
#         参数说明：
#         - score_model: 预训练的score网络（固定不动）
#         - tangent_model: 待训练的 TangentNet 网络
#         - k: 方向一致性中最近邻数量
#         - scale: 用于归一化混合向量的可视化尺度
#         - lambda_*: 损失权重
#         """
#         super().__init__(tangent_model, **kwargs)
#         self.score_model = score_model.eval()  # 固定 score 网络
#         self.k = k
#         self.scale = scale
#         self.lambda_unit = lambda_unit
#         self.lambda_orth = lambda_orth
#         self.lambda_dir = lambda_dir

#     @torch.no_grad()
#     def compute_mixed_vectors(self, points: torch.Tensor, t_tensor: torch.Tensor):
#         """
#         根据 score 模型与 Tangent_net 生成混合向量。
#         返回：
#         - mixed_vecs: (N, 2)
#         - s_vecs: (N, 2)
#         - v_vecs: (N, 2)
#         """
#         s_vecs = self.score_model(points, t_tensor)  # score 场
#         v_vecs = self.model(points, t_tensor)        # tangent 场

#         # 混合向量： m = s + v
#         mixed_vecs = s_vecs + v_vecs
#         return mixed_vecs, s_vecs, v_vecs

#     def get_train_loss(self, batch_size: int) -> torch.Tensor:
#         device = next(self.model.parameters()).device

#         # 采样一批点
#         z = self.path.p_data.sample(batch_size).to(device)
#         t = torch.rand(batch_size, 1).to(device)
#         x = self.path.sample_conditional_path(z, t).to(device)

#         # 计算 m, s, v
#         mixed_vecs, s_vecs, v_vecs = self.compute_mixed_vectors(x, t)

#         # ---- L_unit ----
#         m_norm = torch.norm(mixed_vecs, dim=1)
#         L_unit = ((m_norm - 1) ** 2).mean()

#         # ---- L_orth ----
#         s_unit = F.normalize(s_vecs, dim=1)
#         v_unit = F.normalize(v_vecs, dim=1)
#         L_orth = ( (s_unit * v_unit).sum(dim=1) ** 2 ).mean()

#         # ---- L_dir ----
#         L_dir = self.compute_directional_consistency_loss(x, mixed_vecs, k=self.k)

#         # 总损失
#         L_total = (
#             self.lambda_unit * L_unit +
#             self.lambda_orth * L_orth +
#             self.lambda_dir * L_dir
#         )

#         return L_total

#     def compute_directional_consistency_loss(self, points: torch.Tensor, mixed_vectors: torch.Tensor, k: int = 5):
#         """
#         方向一致性损失函数，鼓励相邻点的混合向量方向保持一致。
#         """
#         unit_vecs = F.normalize(mixed_vectors, dim=1)
#         dists = torch.cdist(points, points)  # (N, N)
#         knn_indices = dists.topk(k=k + 1, largest=False).indices[:, 1:]  # 排除自己
#         neighbors = unit_vecs[knn_indices]  # (N, k, 2)
#         center = unit_vecs.unsqueeze(1)     # (N, 1, 2)
#         cos_sim = F.cosine_similarity(center, neighbors, dim=-1)  # (N, k)
#         return 1 - cos_sim.mean()


