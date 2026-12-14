import os

import torch.nn as nn
import torch.nn.functional as F
import torch
import math
from tqdm import tqdm

import models.diffusion as diffusion
try:
    from torchdiffeq import odeint
except ImportError:
    def odeint(func, y0, time_steps, **kwargs):
        values = [y0]
        for index in range(1, time_steps.numel()):
            dt = time_steps[index] - time_steps[index - 1]
            values.append(values[-1] + dt * func(time_steps[index - 1], values[-1]))
        return torch.stack(values, dim=0)
# from torchdiffeq import odeint_adjoint as odeint
from data.data import Pedestrians, RawData
from on_demand import RefreshController
from edge_interaction_state_update import EdgeInteractionStateUpdater
from target_refresh import (
    TargetRefreshController, TARGET_POLICIES, build_local_inputs, run_local_model
)

def clear_nan(tensor:torch.Tensor):
    tensor[tensor.isnan()]=0
    return tensor

def _is_target_policy(config):
    return getattr(config, "refresh_policy", "baseline") in TARGET_POLICIES


def _destination_acceleration(self_feature, tau):
    desired_speed = self_feature[..., -1].unsqueeze(-1)
    dest_norm = torch.norm(self_feature[..., :2], p=2, dim=-1, keepdim=True)
    safe_norm = torch.where(dest_norm == 0, torch.ones_like(dest_norm), dest_norm)
    dest_direction = self_feature[..., :2] / safe_norm
    return (desired_speed * dest_direction - self_feature[..., 2:4]) / tau


def _model_destination_acceleration(self_feature, tau):
    """Match the decoder's zero-distance handling for cached decode."""
    desired_speed = self_feature[..., -1].unsqueeze(-1)
    dest_norm = torch.norm(self_feature[..., :2], p=2, dim=-1, keepdim=True)
    safe_norm = torch.where(dest_norm == 0, torch.full_like(dest_norm, 0.1), dest_norm)
    dest_direction = self_feature[..., :2] / safe_norm
    return (desired_speed * dest_direction - self_feature[..., 2:4]) / tau


def _new_pedestrian_flags(data):
    """Mark only active-mask rising edges as newly entered pedestrians."""
    active = data.mask_p > 0
    previous = torch.zeros_like(active)
    previous[..., 1:, :] = active[..., :-1, :]
    return (active & ~previous).long()



def _observation_flags(data, config, entry):
    """Only state injection follows the observation window. Events stay edge-triggered."""
    mode = getattr(config, 'observation_mode', 'entry')
    if mode == 'entry':
        return entry
    if mode == 'window':
        return (data.mask_p.bool() & ~data.mask_p_pred.bool()).long()
    raise ValueError(f'Unknown observation mode: {mode}')


def _merge_edge_cached_context(cached_context, refreshed_context, target_local, target_mask):
    """Merge locally re-encoded interaction context rows into the full cache."""
    if cached_context is None:
        return refreshed_context
    if len(cached_context) == 4:
        merged = [value.clone() if value is not None else None for value in cached_context]
        for index in range(3):
            if merged[index] is not None and refreshed_context[index] is not None:
                merged[index][:, target_mask[0], ...] = refreshed_context[index][:, target_local, ...]
        merged[3] = torch.cat((merged[0], merged[1], merged[2]), dim=-1)
        return tuple(merged)
    merged = [value.clone() if value is not None else None for value in cached_context]
    for index in range(min(len(merged), len(refreshed_context))):
        if merged[index] is not None and refreshed_context[index] is not None:
            merged[index][:, target_mask[0], ...] = refreshed_context[index][:, target_local, ...]
    if len(merged) >= 3:
        merged[2] = torch.cat((merged[0], merged[1]), dim=-1)
    return tuple(merged)


def _local_encode_edge_context(
    pre_model, x, beta, full_context, target_mask, layers, time_emb=None
):
    """Re-encode only the dependency-closed subgraph for selected targets."""
    inputs = build_local_inputs(x, beta, full_context, target_mask, layers)
    if inputs is None:
        return None, 0, 0, None
    local_x, local_beta, local_context, target_local, source = inputs
    local_time_emb = None if time_emb is None else time_emb[:, source, ...]
    refreshed = pre_model.encode_cached_context(
        local_x, local_beta, local_context, time_emb=local_time_emb
    )
    source_count = int(source.numel())
    local_edges = int(local_context[3].shape[-1] * source_count)
    return refreshed, source_count, local_edges, target_local

def _refresh_target_geometry(
    ped, p_cur, v_cur, a_cur, dest_cur, obstacles, target_mask,
    ped_features, obs_features, dest_features, near_ped_idx,
    neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
):
    """Update cached geometry rows for the selected batch-one targets."""
    if target_mask.shape[0] != 1:
        raise ValueError("target-local geometry currently supports batch size one")
    target_index = torch.nonzero(target_mask[0], as_tuple=False).flatten()
    if target_index.numel() == 0:
        return (
            ped_features, obs_features, dest_features, near_ped_idx,
            neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, 0
        )
    values = ped.get_relative_features_for_targets(
        p_cur.unsqueeze(-3), v_cur.unsqueeze(-3), a_cur.unsqueeze(-3),
        dest_cur.unsqueeze(-3), obstacles, target_index,
        args.topk_ped, args.sight_angle_ped, args.dist_threshold_ped,
        args.topk_obs, args.sight_angle_obs, args.dist_threshold_obs,
    )
    ped_sub, obs_sub, dest_sub, idx_sub, mask_sub, obs_idx_sub, obs_mask_sub = values
    ped_sub = ped_sub.squeeze(1)
    obs_sub = obs_sub.squeeze(1)
    dest_sub = dest_sub.squeeze(1)
    idx_sub = idx_sub.squeeze(1)
    mask_sub = mask_sub.squeeze(1)
    obs_idx_sub = obs_idx_sub.squeeze(1)
    obs_mask_sub = obs_mask_sub.squeeze(1)
    ped_features[:, target_index] = ped_sub
    obs_features[:, target_index] = obs_sub
    dest_features[:, target_index] = dest_sub
    near_ped_idx[:, target_index] = idx_sub
    neigh_ped_mask[:, target_index] = mask_sub
    near_obstacle_idx[:, target_index] = obs_idx_sub
    neigh_obs_mask[:, target_index] = obs_mask_sub
    return (
        ped_features, obs_features, dest_features, near_ped_idx,
        neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, int(target_index.numel())
    )


class PhysicalVelocityNet(nn.Module):
    """预测物理守恒速度场"""

    def __init__(self, grid_rows, grid_cols, embed_dim=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),  # 输入密度场
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 2, 3, padding=1)  # 输出v_x, v_y场
        )

    def forward(self, rho):
        v_field = self.conv(rho.unsqueeze(1))  # [B, 2, H, W]
        return v_field.permute(0, 2, 3, 1)  # [B, H, W, 2]

class VelocityFusion(nn.Module):
    """动态融合权重网络"""

    def __init__(self, embed_dim=8):
        super().__init__()
        self.rho_proj = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU()
        )
        self.mlp = nn.Linear(embed_dim, 1)

    def forward(self, rho):
        B, H, W = rho.shape
        alpha = torch.sigmoid(
            self.mlp(self.rho_proj(rho.view(B, H * W, 1)))
        ).view(B, H, W, 1)
        return alpha * 0.9 + 0.05  # 限制在[0.05,0.95]避免完全偏向

class DensityODE(nn.Module, Pedestrians):
    def __init__(self, model, t_len, grid_size, min_x, min_y, grid_rows, grid_cols, topk_ped,
                 sight_angle_ped, dist_threshold_ped, topk_obs, sight_angle_obs, dist_threshold_obs, esti_goal,
                 pred_collision, node_embed_dim, phys_embed_dim, fusion_embed_dim,fused_v ):
        super().__init__()
        self.t_len = t_len
        
        nodes = grid_rows * grid_cols
        self.nodes = nodes + 1

        self.model = model
        self.topk_ped = topk_ped
        self.sight_angle_ped = sight_angle_ped
        self.dist_threshold_ped = dist_threshold_ped
        self.topk_obs = topk_obs
        self.sight_angle_obs = sight_angle_obs
        self.dist_threshold_obs = dist_threshold_obs
        self.esti_goal = esti_goal

        self.embed_dim = node_embed_dim  
        self.node_w = nn.Parameter(torch.randn(self.nodes, self.embed_dim) * 0.01)
        self.node_b = nn.Parameter(torch.randn(self.nodes, self.embed_dim) * 0.01)
        self.temperature = nn.Parameter(torch.tensor(1.0))

        self.min_x = min_x
        self.min_y = min_y
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.grid_size = grid_size

        self.register_buffer('grid_centers', self._precompute_grid_centers())
        self.fused_v = fused_v
        if self.fused_v:
            self.phys_net = PhysicalVelocityNet(
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                embed_dim=phys_embed_dim
            )
            self.fusion_net = VelocityFusion(embed_dim=fusion_embed_dim)
        self.pred_collision = pred_collision

    def compute_fused_velocity(self, positions, rho, v_traj):
        """解耦速度计算核心方法"""
        B, N, _ = positions.shape

        # 2. 物理速度场 (宏观)
        v_phys_field = self.phys_net(rho)  # [B, grid_rows, grid_cols, 2]

        # 3. 物理场插值到个体位置
        nan_mask = positions.isnan().any(dim=-1, keepdim=True)  # [B, N, 1]
        positions_valid = positions.clone()
        positions_valid = torch.where(nan_mask.expand_as(positions_valid),
                                      torch.full_like(positions_valid, -10.0),
                                      positions_valid)  # 用 -10 替换 NaN

        grid_coords = (positions_valid - torch.tensor([self.min_x, self.min_y], device=positions.device))
        grid_coords = (grid_coords / self.grid_size).clamp(0, 1) * 2 - 1  # 归一化到[-1,1]

        v_phys = F.grid_sample(
            v_phys_field.permute(0, 3, 1, 2),  # [B, 2, H, W]
            grid_coords.unsqueeze(2),  # [B, N, 1, 2]
            align_corners=False,
            mode='bilinear'
        ).squeeze(3).permute(0, 2, 1)  # [B, N, 2]

        # 4. 动态融合 (基于局部密度)
        alpha = self.fusion_net(rho)  # [B, grid_rows, grid_cols, 1]
        alpha_sampled = F.grid_sample(
            alpha.permute(0, 3, 1, 2),
            grid_coords.unsqueeze(2),
            align_corners=False
        ).squeeze([2, 3])  # [B, N, 1]
        alpha_sampled = alpha_sampled.permute(0, 2, 1)

        
        v_phys = torch.where(nan_mask.expand_as(v_phys), torch.zeros_like(v_phys), v_phys)
        v_traj = torch.where(nan_mask.expand_as(v_traj), torch.zeros_like(v_traj), v_traj)
        alpha_sampled = torch.where(nan_mask, torch.zeros_like(alpha_sampled), alpha_sampled)

        return alpha_sampled * v_phys + (1 - alpha_sampled) * v_traj

    def _precompute_grid_centers(self):
        """预计算所有真实格子的中心坐标"""
        cols = torch.arange(self.grid_cols, dtype=torch.float32, device=self.node_w.device) + 0.5
        rows = torch.arange(self.grid_rows, dtype=torch.float32, device=self.node_w.device) + 0.5
        grid_x = cols * self.grid_size + self.min_x
        grid_y = rows * self.grid_size + self.min_y
        centers = torch.stack(torch.meshgrid(grid_x, grid_y, indexing='xy'), dim=-1)  # [grid_rows, grid_cols, 2]
        return centers

    def set_data(self, data: RawData):
        self.position = []
        self.velocity = []
        self.acceleration = []

        if self.pred_collision:
            self.collision = []


        self.data = data
        self.ped_features = self.data.ped_features[..., 0, :, :, :]
        self.obs_features = self.data.obs_features[..., 0, :, :, :]
        self.self_features = self.data.self_features[..., 0, :, :]
        self.position.append(self.data.position[..., 0, :, :])
        self.velocity.append(self.data.velocity[..., 0, :, :])
        self.acceleration.append(self.data.acceleration[..., 0, :, :])
        self.dest_idx_cur = self.data.dest_idx[..., 0, :]
        self.dest_num = self.data.dest_num
        self.waypoints = self.data.waypoints
        # self.obstacles = self.data.obstacles
        self.new_peds_flag = _new_pedestrian_flags(self.data)
        self.mask_p_ = self.data.mask_p_pred.clone().long()
        self.mask_a_ = self.data.mask_a_pred.clone().long()
        self.desired_speed = self.data.self_features[..., 0, :, -1].unsqueeze(-1)
        self.history_features = self.data.self_hist_features[..., 0, :, :, :]
        self.history_features[self.history_features.isnan()] = 0
        self.near_ped_idx = self.data.near_ped_idx[..., 0, :, :]
        self.neigh_ped_mask = data.neigh_ped_mask[..., 0, :, :]
        self.near_obstacle_idx = data.near_obstacle_idx[..., 0, :, :]
        self.neigh_obs_mask = data.neigh_obs_mask[..., 0, :, :]
        self.curr = torch.cat((self.position[0], self.velocity[0], self.acceleration[0]), dim=-1)  # *c, n, 3
        self.dest_cur = self.data.destination[..., 0, :, :]  # *c, N, 2
        self.dest_idx_cur = self.data.dest_idx[..., 0, :]  # *c, N
        self.obstacles = self.data.obstacles.unsqueeze(0).repeat(self.near_obstacle_idx.shape[0], 1, 1)
        self.time_unit = data.time_unit
    def position_to_grid_probs(self, coords: torch.Tensor) -> torch.Tensor:
        """可微分的格子分配，返回每个坐标属于每个格子的概率"""

        B, ped = coords.shape[:2]
        device = coords.device

        # 分离坐标并检测NaN
        x, y = coords[..., 0], coords[..., 1]
        nan_mask = torch.isnan(x) | torch.isnan(y)
        valid_mask = ~nan_mask

        # 初始化概率张量 (包含虚拟格子)
        total_grids = self.grid_rows * self.grid_cols + 1
        probs = torch.zeros(B, ped, total_grids, device=device)

        # 处理有效坐标 (软分配)
        if valid_mask.any():
            valid_coords = coords[valid_mask]  # [N_valid, 2]

            # 计算到所有真实格子的距离 (向量化)
            dist = valid_coords.unsqueeze(1) - self.grid_centers.view(-1, 2)  # [N_valid, grid_rows*grid_cols, 2]
            dist_norm = torch.norm(dist, dim=-1)  # [N_valid, grid_rows*grid_cols]

            # 稳定的概率计算
            logits = -dist_norm.pow(2) * torch.clamp(self.temperature, min=1e-3, max=1e3)
            valid_probs = torch.softmax(logits, dim=-1)  # [N_valid, grid_rows*grid_cols]

            # 填充到结果张量 (不填充虚拟格子部分)
            batch_idx, ped_idx = torch.where(valid_mask)
            probs[batch_idx, ped_idx, :-1] = valid_probs[torch.arange(len(batch_idx))]

        # 处理NaN坐标 (硬分配)
        batch_idx, ped_idx = torch.where(nan_mask)
        probs[batch_idx, ped_idx, -1] = 1.0

        # 数值稳定性检查
        assert not torch.isnan(probs).any(), "Probability contains NaN!"
        return probs

    def grid_to_rho(self, grid_probs: torch.Tensor) -> torch.Tensor:
        """可微分的密度计算"""
        real_grid_probs = grid_probs[..., :-1]  # [B, ped, grid_rows*grid_cols]
        rho = real_grid_probs.sum(dim=1)  # [B, grid_rows*grid_cols]
        return rho.view(-1, self.grid_rows, self.grid_cols)

    def get_crossing_weights(self, pos1, pos2):
        """可微分的网格跨越权重计算"""
        # 1. 获取概率分布（移除虚拟格子）
        probs1 = self.position_to_grid_probs(pos1)[..., :-1]  # [B, N, grids]
        probs2 = self.position_to_grid_probs(pos2)[..., :-1]

        # 2. 概率平滑与归一化
        probs1 = (probs1 + 1e-10) / (probs1.sum(dim=-1, keepdim=True) + 1e-10 * probs1.shape[-1])
        probs2 = (probs2 + 1e-10) / (probs2.sum(dim=-1, keepdim=True) + 1e-10 * probs2.shape[-1])

        # 3. 计算JS散度（Jensen-Shannon Divergence）
        m = 0.5 * (probs1 + probs2)
        log_p1 = torch.log(probs1)
        log_p2 = torch.log(probs2)
        log_m = torch.log(m)

        # KL(P1 || M)
        kl_p1_m = (probs1 * (log_p1 - log_m)).sum(dim=-1)
        # KL(P2 || M)
        kl_p2_m = (probs2 * (log_p2 - log_m)).sum(dim=-1)

        js_div = 0.5 * (kl_p1_m + kl_p2_m)  # [B, N]

        # 4. 生成可微分权重
        crossing_weight = torch.sigmoid(self.temperature * (js_div - 0.1))
        return crossing_weight.clamp(0.01, 0.99)  # 限制范围保持梯度稳定性

    def forward(self, t, rho):
        B, row, col = rho.shape
        assert row == self.grid_rows and col == self.grid_cols

        t_index = (t).long()
        self.pred_next(t_index)

        # 使用可微分的位置到格子分配
        grid_probs_next = self.position_to_grid_probs(self.position[t_index + 1])
        pred_rho = self.grid_to_rho(grid_probs_next)

        # 1. 数据准备
        B, ped = self.velocity[t_index].shape[:2]
        device = self.velocity[t_index].device

        # 获取当前和下一时刻的格子概率分布
        senders_in_probs = self.position_to_grid_probs(self.position[t_index])  # [B, ped, nodes]
        receivers_in_probs = grid_probs_next  # [B, ped, nodes]

        # 计算位置last的格子分布
        position_last = self.position[t_index + 1] + self.velocity[t_index + 1] * self.time_unit
        senders_out_probs = receivers_in_probs
        receivers_out_probs = self.position_to_grid_probs(position_last)

        # 获取嵌入向量
        w_emb = self.node_w[:-1]  # [nodes, embed_dim]
        b_emb = self.node_b[:-1] # [nodes, embed_dim]

        # 计算加权平均的嵌入向量
        w_in_senders = torch.einsum('bpn,nd->bpd', senders_in_probs[..., :-1], w_emb)  # [B, ped, embed_dim]
        w_in_receivers = torch.einsum('bpn,nd->bpd', receivers_in_probs[..., :-1], w_emb)
        b_in_senders = torch.einsum('bpn,nd->bpd', senders_in_probs[..., :-1], b_emb)
        b_in_receivers = torch.einsum('bpn,nd->bpd', receivers_in_probs[..., :-1], b_emb)

        v_in = torch.norm(self.velocity[t_index], dim=-1)  # [B, ped]
        crossing_weight_in = self.get_crossing_weights(self.position[t_index], self.position[t_index])


        # 计算流入量
        w_in = torch.einsum('bpd,bpd->bp', w_in_senders, w_in_receivers)  # [B, ped]
        b_in = torch.einsum('bpd,bpd->bp', b_in_senders, b_in_receivers)  # [B, ped]
        inflow = (w_in * v_in * crossing_weight_in + b_in)  # [B, ped]

        # 计算rho的加权聚合
        rho_ext = torch.cat([rho.view(B, -1), torch.zeros((B, 1), device=rho.device)], dim=-1)  # [B, nodes]
        rho_senders = torch.einsum('bpn,bn->bp', senders_in_probs, rho_ext)  # [B, ped]

        weighted_inflow = inflow * rho_senders  # [B, ped]

        # 使用概率分布进行聚合
        inflows = torch.einsum('bp,bpn->bn', weighted_inflow, receivers_in_probs[..., :-1])  # [B, nodes]

        # 计算流出量
        w_senders_out = torch.einsum('bpn,nd->bpd', senders_out_probs[..., :-1], w_emb)
        w_receivers_out = torch.einsum('bpn,nd->bpd', receivers_out_probs[..., :-1], w_emb)
        b_senders_out = torch.einsum('bpn,nd->bpd', senders_out_probs[..., :-1], b_emb)
        b_receivers_out = torch.einsum('bpn,nd->bpd', receivers_out_probs[..., :-1], b_emb)

        v_out = torch.norm(self.velocity[t_index + 1], dim=-1)  # [B, ped]
        crossing_weight_out = self.get_crossing_weights(self.position[t_index + 1], position_last)


        w_out = torch.einsum('bpd,bpd->bp', w_senders_out, w_receivers_out)
        b_out = torch.einsum('bpd,bpd->bp', b_senders_out, b_receivers_out)
        outflow = (w_out * v_out * crossing_weight_out + b_out)  # [B, ped]

        # 使用概率分布进行聚合
        outflows = torch.einsum('bp,bpn->bn', outflow, senders_out_probs[..., :-1])  # [B, nodes]
        pred_rho = pred_rho.view(B, -1)  # [B, nodes]
        outflows = outflows * pred_rho
        # 计算净流量
        flows = inflows - outflows # 去掉虚拟格子

        return flows.view_as(rho)

    def pred_next(self, t):
        beta = 0.  # 归一化时间
        beta = torch.full((self.acceleration[t].shape[0],), beta, device=self.position[0].device)
        a_next, pred_collision = self.model(x=self.acceleration[t] , #c, n, 2
                            beta=beta,
                            context=(self.curr,
                                    self.neigh_ped_mask.detach(),
                                    self.self_features.detach(),
                                    self.near_ped_idx.detach(),
                                    self.history_features.detach(),
                                    self.obstacles.detach(),
                                    self.near_obstacle_idx.detach(),
                                    self.neigh_obs_mask.detach()),
                            nei_list=None,
                            t=None)  #chec**
        if self.pred_collision:
            self.collision.append(pred_collision)
        if self.fused_v:
            current_rho = self.grid_to_rho(
                self.position_to_grid_probs(self.position[t])
            )
            fused_v = self.compute_fused_velocity(self.position[t], current_rho, self.velocity[t])
        else:
            fused_v = self.velocity[t]
        self.acceleration.append(a_next)
        self.velocity.append(fused_v + self.acceleration[t] * self.time_unit)  # *c, n, 2
        self.position.append(self.position[t] + self.velocity[t] * self.time_unit)

        # update destination & mask_p
        # out_of_bound = torch.tensor(float('nan'), device=self.position[t].device)
        dis_to_dest = torch.norm(self.position[t].detach() - self.dest_cur, p=2, dim=-1)

        # 更新 dest_idx_cur（不改原始变量 inplace）
        dest_idx_cur = self.dest_idx_cur.clone()
        mask_arrived = dis_to_dest < 0.5
        dest_idx_cur[mask_arrived] += 1

        # clip 越界
        mask_oob = dest_idx_cur > self.dest_num - 1
        pos_next = self.position[t + 1].clone()
        # pos_next[mask_oob] = out_of_bound
        self.position[t + 1] = pos_next

        dest_idx_cur[mask_oob] -= 1
        self.dest_idx_cur = dest_idx_cur  # 覆盖回去

        # 获取当前目的地
        dest_idx_cur_ = dest_idx_cur.unsqueeze(-2).unsqueeze(-1)  # *c, 1, n, 1
        dest_idx_cur_ = dest_idx_cur_.repeat(*([1] * (dest_idx_cur_.dim() - 1) + [2]))
        self.dest_cur = torch.gather(self.waypoints, -3, dest_idx_cur_).squeeze(1)  # *c, n, 2

        # update everyone's state
        p_cur = self.position[t + 1]
        v_cur = self.velocity[t + 1]
        a_cur = self.acceleration[t + 1]

        # update hist_v
        # hist_v = self.state_features[2][..., :, 2:-3]  # *c, n, 2*x
        # hist_v_new = hist_v.clone()
        # hist_v_new[..., :, :-2] = hist_v_new[..., :, 2:]
        # hist_v_new[..., :, -2:] = self.velocity[t + 1]

        # 处理新加入的行人
        if t < self.t_len - 1:
            new_idx = self.new_peds_flag[..., t + 1, :]  # c, n
            if torch.sum(new_idx) > 0:
                pos_next = self.position[t + 1].clone()
                vel_next = self.velocity[t + 1].clone()
                acc_next = self.acceleration[t + 1].clone()
                dest_next = self.dest_cur.clone()
                # hist_v_next = hist_v_new.clone()
                dest_idx_next = dest_idx_cur.clone()

                pos_next[new_idx == 1] = self.data.position[..., t + 1, :, :][new_idx == 1]
                vel_next[new_idx == 1] = self.data.velocity[..., t + 1, :, :][new_idx == 1]
                acc_next[new_idx == 1] = self.data.acceleration[..., t + 1, :, :][new_idx == 1]
                dest_next[new_idx == 1] = self.data.destination[..., t + 1, :, :][new_idx == 1]
                dest_idx_next[new_idx == 1] = self.data.dest_idx[..., t + 1, :][new_idx == 1]
                # hist_v_next[new_idx == 1] = self.data.self_features[..., t + 1, :, 2:-3][new_idx == 1]

                self.position[t + 1] = pos_next
                self.velocity[t + 1] = vel_next
                self.acceleration[t + 1] = acc_next
                self.dest_cur = dest_next
                self.dest_idx_cur = dest_idx_next
                # hist_v_new = hist_v_next
        self.curr = torch.cat((self.position[t + 1], self.velocity[t + 1], self.acceleration[t + 1]), dim=-1).detach()

        if self.esti_goal == 'acce':
            new_traj = self.curr.clone().unsqueeze(-2)
            self.history_features = torch.cat([self.history_features[..., 1:, :], new_traj], dim=-2)
            # self.history_features[self.history_features.isnan()] = 0
            history_features = self.history_features.clone()
            history_features[history_features.isnan()] = 0
            self.history_features = history_features
        elif self.esti_goal=='pos':
            if self.config.history_dim == 2:
                self.history_features[..., :-1, :] = self.history_features[:, 1:, :].clone()  # history_features: n, len, 6
                self.history_features[..., -1, :2] = p_cur.clone()

        # calculate features
        ped_features, obs_features, dest_features, near_ped_idx, neigh_ped_mask, near_obstacle_idx, neigh_obs_mask = self.get_relative_features(
            p_cur.unsqueeze(-3).detach(), v_cur.unsqueeze(-3).detach(), a_cur.unsqueeze(-3).detach(),
            self.dest_cur.unsqueeze(-3).detach(), self.obstacles, self.topk_ped, self.sight_angle_ped,
            self.dist_threshold_ped, self.topk_obs, self.sight_angle_obs, self.dist_threshold_obs)

        self.ped_features = ped_features.squeeze(1)
        self.obs_features = obs_features.squeeze(1)
        dest_features = dest_features.squeeze(1)
        self.near_ped_idx = near_ped_idx.squeeze(1)
        self.neigh_ped_mask = neigh_ped_mask.squeeze(1)
        self.near_obstacle_idx = near_obstacle_idx.squeeze(1)
        self.neigh_obs_mask = neigh_obs_mask.squeeze(1)

        self.self_features = torch.cat((dest_features, v_cur, a_cur, self.desired_speed), dim=-1)

class DiffeqSolver(nn.Module):
    def __init__(self, odefunc, method, odeint_rtol=1e-4, odeint_atol=1e-5):
        nn.Module.__init__(self)

        self.ode_method = method
        self.odefunc = odefunc

        self.rtol = odeint_rtol
        self.atol = odeint_atol

    def forward(self, first_point, time_steps_to_predict):
        ode_pred_rho = odeint(self.odefunc,
                              first_point,
                              time_steps_to_predict,
                              rtol=self.rtol,
                              atol=self.atol,
                              method=self.ode_method)

        nn_pred_a = self.odefunc.acceleration
        nn_pred_p = self.odefunc.position
        pred_collision = self.odefunc.collision if self.odefunc.pred_collision else None

        nn_pred_a = torch.stack(nn_pred_a, dim=1)  # 将 nn_pred_v 转为 tensor
        nn_pred_p = torch.stack(nn_pred_p, dim=1)  # 将 position 转为 tensor
        nn_pred_collision = torch.stack(pred_collision, dim=1) if pred_collision is not None else None
        ode_pred_rho = ode_pred_rho.permute(1, 0, 2, 3)  # 调整维度顺序为 (batch_size, time_steps, rows, cols)


        mask_a = self.odefunc.mask_a_.unsqueeze(-1)  # 确保维度匹配
        nn_pred_a = torch.where(mask_a != 0, nn_pred_a, torch.zeros_like(nn_pred_a))

        # 处理 nn_pred_p（替换 NaN 为 0）
        mask_p = self.odefunc.mask_p_.unsqueeze(-1)  # 确保维度匹配
        nn_pred_p = torch.where(mask_p != 0, nn_pred_p, torch.zeros_like(nn_pred_p))
        return nn_pred_a[:, 1:, ...], ode_pred_rho[:, 1:, ...], nn_pred_p[:, 1:, ...], nn_pred_collision

class CoupledModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        ST_net = getattr(diffusion, config.diffnet)
        self.pre_model = ST_net(config)
        # self.load_model(config.model_dir)
        self.horizon = config.valid_steps - 1
        self.config = config
        object.__setattr__(self, "interaction_state_updater", None)
        updater_path = getattr(config, "interaction_state_checkpoint", None)
        if updater_path:
            updater_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            object.__setattr__(
                self,
                "interaction_state_updater",
                EdgeInteractionStateUpdater.load_checkpoint(
                    updater_path, device=updater_device
                ),
            )
            self.interaction_state_updater.eval()
            for parameter in self.interaction_state_updater.parameters():
                parameter.requires_grad_(False)

        # 时间参数
        self.ode_method = config.ode_method
        self.atol = config.odeint_atol
        self.rtol = config.odeint_rtol
        self.grid_size = config.grid_size
        self.min_x = config.min_x
        self.min_y = config.min_y
        self.grid_rows = config.grid_rows
        self.grid_cols = config.grid_cols
        self.pred_collision = config.pred_collision


        self.tau = config.tau1 / config.tau2  

        self.odefunc = DensityODE(self.pre_model, config.valid_steps, self.grid_size,
                                  self.min_x, self.min_y, self.grid_rows, self.grid_cols, self.config.topk_ped, self.config.sight_angle_ped,
                             self.config.dist_threshold_ped, self.config.topk_obs,
                             self.config.sight_angle_obs, self.config.dist_threshold_obs, self.config.esti_goal, self.pred_collision,
                            self.config.node_embed_dim, self.config.phys_embed_dim, self.config.fusion_embed_dim, self.config.fused_v)

        self.diffeq_solver = DiffeqSolver(self.odefunc,
                                          self.ode_method,
                                          odeint_rtol=self.rtol,
                                          odeint_atol=self.atol)


    def forward(self, batch, lam_1=1.0, lam_2=1.0):
        time_steps_to_predict = torch.arange(start=0, end=self.horizon + 1, step=1).float().to(batch.labels.device)
        # time_steps_to_predict = time_steps_to_predict / len(time_steps_to_predict)
        self.odefunc.set_data(batch)
        position_start = batch.labels[..., 0, :, :2]
        grid = self.odefunc.position_to_grid_probs(position_start)
        first_point = self.odefunc.grid_to_rho(grid)
        nn_pred_a, ode_pred_rho, position, pred_collision = self.diffeq_solver(first_point, time_steps_to_predict)

        batch.labels[self.odefunc.mask_a_ == 0] = 0.
        rho_lable = self.odefunc.position_to_grid_probs(batch.labels[..., 1:, :, :2].reshape(-1, *position_start.shape[1:]))
        rho_lable = self.odefunc.grid_to_rho(rho_lable)
        rho_lable = rho_lable.view(position_start.shape[0], self.horizon, self.grid_rows, self.grid_cols)
        collision_label = batch.labels[:, 1:, :, 6:] if self.pred_collision else None

        true_a = batch.labels[:, 1:, :, 4:6]
        true_p = batch.labels[:, 1:, :, :2]
        loss_nn_a = F.mse_loss(nn_pred_a, true_a)
        loss_ode_rho = self.physics_loss(ode_pred_rho, rho_lable)
        loss_nn_position = F.mse_loss(position, true_p)
    
        if self.pred_collision:
            collision_pred_loss = F.binary_cross_entropy(pred_collision, collision_label, reduction='sum')
            loss = lam_1 * (loss_nn_a + loss_nn_position + collision_pred_loss) + lam_2 * (loss_ode_rho)
        else:
            collision_pred_loss = torch.tensor(0.0, device=batch.labels.device)
            loss = lam_1 * (loss_nn_a + loss_nn_position) + lam_2 * (loss_ode_rho)


        return {
            'loss': loss,
            'loss_nn_a': loss_nn_a,
            'loss_nn_position': loss_nn_position,
            'loss_ode_rho': loss_ode_rho,
            'loss_nn_collision': collision_pred_loss,
        }

    def physics_loss(self, ode_pred, label):
        # 创建有效掩码 (排除虚拟格子)
        valid_mask = (label > 0).float()

        # 密度加权
        weights = 1 + label * 20  # 放大高密度区域权重

        # 只计算有效区域的损失
        loss = (weights * valid_mask * (ode_pred - label) ** 2).sum()
        loss /= (valid_mask.sum() + 1e-6)

        return loss
    def load_model(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path {model_path} does not exist.")
        data = torch.load(str(f'{model_path}/model-best.pt'))
        self.pre_model.load_state_dict(data['model'])
        print(f"prediction Model loaded from {model_path} successfully.")

    def simulate(self, data, t_start=0):
        if getattr(self.config, 'depth_rollout', False):
            from models.depth import rollout
            return rollout(self, data, t_start)
        args = self.config
        # if load_model:
        #     self.load_model(args, set_model=False, finetune_flag=self.finetune_flag)
        ped = Pedestrians()
        destination = data.destination
        waypoints = data.waypoints
        obstacles = data.obstacles
        mask_p_ = data.mask_p_pred.clone().long()  # *c, t, n

        desired_speed = data.self_features[..., t_start, :, -1].unsqueeze(-1)  # *c, n, 1

        if self.config.esti_goal == 'acce':
            history_features = data.self_hist_features[..., t_start, :, :, :]
            history_features = clear_nan(history_features)
        elif self.config.esti_goal == 'pos':
            raise NotImplementedError
            # hist_pos = data.self_hist_features[...,t_start, :, :, :2]
            # hist_vel = torch.zeros_like(hist_pos, device=hist_pos.device)
            # hist_acce = torch.zeros_like(hist_pos, device=hist_pos.device)
            # hist_vel[:,1:,:] = data.self_hist_features[...,t_start, :, :-1, 2:4]
            # hist_acce[:,2:,:] = data.self_hist_features[...,t_start, :, :-2, 4:6]
            # history_features = torch.cat((hist_pos, hist_vel, hist_acce), dim=-1)
            # history_features = clear_nan(history_features)
        ped_features = data.ped_features[..., t_start, :, :, :]
        obs_features = data.obs_features[..., t_start, :, :, :]
        self_feature = data.self_features[..., t_start, :, :]

        near_ped_idx = data.near_ped_idx[..., t_start, :, :]
        neigh_ped_mask = data.neigh_ped_mask[..., t_start, :, :]
        near_obstacle_idx = data.near_obstacle_idx[..., t_start, :, :]
        neigh_obs_mask = data.neigh_obs_mask[..., t_start, :, :]

        a_cur = data.acceleration[..., t_start, :, :]  # *c, N, 2
        v_cur = data.velocity[..., t_start, :, :]  # *c, N, 2
        p_cur = data.position[..., t_start, :, :]  # *c, N, 2
        curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)  # *c, N, 6
        dest_cur = data.destination[..., t_start, :, :]  # *c, N, 2
        dest_features = dest_cur - p_cur
        dest_features[dest_features.isnan()] = 0.
        dest_idx_cur = data.dest_idx[..., t_start, :]  # *c, N
        dest_num = data.dest_num

        p_res = torch.zeros(data.position.shape, device=args.device)  # *c, t, n, 2
        v_res = torch.zeros(data.velocity.shape, device=args.device)  # *c, t, n, 2
        a_res = torch.zeros(data.acceleration.shape, device=args.device)  # *c, t, n, 2
        dest_force_res = torch.zeros(data.acceleration.shape, device=args.device)
        ped_force_res = torch.zeros(data.acceleration.shape, device=args.device)

        p_res[..., :t_start + 1, :, :] = data.position[..., :t_start + 1, :, :]
        v_res[..., :t_start + 1, :, :] = data.velocity[..., :t_start + 1, :, :]
        a_res[..., :t_start + 1, :, :] = data.acceleration[..., :t_start + 1, :, :]

        mask_p_new = torch.zeros(mask_p_.shape, device=mask_p_.device)
        mask_p_new[..., :t_start + 1, :] = data.mask_p[..., :t_start + 1, :].long()

        new_peds_flag = _new_pedestrian_flags(data)  # c, t, n
        observation = _observation_flags(data, self.config, new_peds_flag)
        target_policy = _is_target_policy(self.config)
        learned_edge_policy = getattr(self.config, "refresh_policy", "") in {
            "learned_edge_interaction_state",
            "learned_edge_interaction_state_local",
        }
        safe_target_policy = getattr(self.config, "refresh_policy", "") in {"target_adaptive_safe", "error_budget_feature_sparse"}
        feature_cache_policy = getattr(self.config, "refresh_policy", "") in {
            "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode",
            "error_budget_feature_sparse", "risk_budget_feature_sparse",
            "risk_budget_global_feature_sparse",
            "learned_edge_interaction_state",
        }
        risk_feature_policy = getattr(self.config, "refresh_policy", "") in {
            "risk_budget_feature_sparse", "risk_budget_global_feature_sparse"
        }
        global_risk_feature_policy = getattr(self.config, "refresh_policy", "") == "risk_budget_global_feature_sparse"
        local_feature_cache_policy = getattr(self.config, "refresh_policy", "") in {
            "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode",
            "risk_budget_feature_sparse"
        }
        sparse_decode_policy = getattr(self.config, "refresh_policy", "") == "paper_feature_sparse_local"
        edge_policy_stats = None
        if learned_edge_policy:
            edge_policy_stats = {
                "policy": (
                    "learned_edge_interaction_state_local"
                    if bool(getattr(self.config, "interaction_state_local_refresh", False))
                    else "learned_edge_interaction_state"
                ),
                "total_steps": 0,
                "active_agent_steps": 0,
                "full_refresh_steps": 0,
                "full_refresh_agents": 0,
                "reused_steps": 0,
                "state_update_steps": 0,
                "state_update_calls": 0,
                "risk_refresh_steps": 0,
                "risk_candidate_steps": 0,
                "risk_refresh_agents": 0,
                "topology_refresh_steps": 0,
                "topology_refresh_agents": 0,
                "topology_candidate_steps": 0,
                "topology_turnover_sum": 0.0,
                "topology_turnover_count": 0,
                "new_entry_refresh_steps": 0,
                "new_entry_refresh_agents": 0,
                "age_refresh_steps": 0,
                "age_refresh_agents": 0,
                "risk_evaluations": 0,
                "risk_positive_agents": 0,
                "edge_check_steps": 0,
                "skipped_check_steps": 0,
                "initial_refresh_steps": 0,
                "local_refresh_steps": 0,
                "local_refresh_targets": 0,
                "local_refresh_sources": 0,
                "local_refresh_edges": 0,
                "global_refresh_steps": 0,
            }
        if target_policy:
            refresh_controller = TargetRefreshController.from_config(self.config, device=p_cur.device)
        else:
            controller_config = self.config
            if learned_edge_policy:
                controller_config = self.config.copy()
                controller_config["refresh_policy"] = "periodic"
            refresh_controller = RefreshController.from_config(controller_config, device=p_cur.device)
        cached_a_next = None
        cached_interaction = None
        cached_context = None
        cached_interaction = None
        cached_interaction_index = None
        cached_interaction_mask = None
        interaction_state_age = None
        topology_change_streak = None
        feature_time_emb = None
        if feature_cache_policy:
            # beta is fixed at zero in the acceleration simulator. Reusing the
            # resulting [beta, sin(beta), cos(beta)] tensor removes one set of
            # elementwise kernels from every decode step.
            feature_time_emb = torch.zeros(
                (p_cur.shape[0], p_cur.shape[1], 3),
                dtype=p_cur.dtype,
                device=p_cur.device,
            )
            feature_time_emb[..., 2] = 1

        for t in tqdm(range(t_start, data.num_frames)):
            edge_geometry_ready = False
            p_res[..., t, :, :] = p_cur
            v_res[..., t, :, :] = v_cur
            a_res[..., t, :, :] = a_cur
            # mask_p_new[..., t, ~p_cur[:, 0].isnan()] = 1
            mask_p_new[..., t, :][~p_cur[..., 0].isnan()] = 1

            # a_next = self.diffusion.sample(*state_features)[0]
            if self.config.esti_goal == 'acce':
                beta = 0.  # 归一化时间
                beta = torch.full((p_cur.shape[0],), beta, device=p_cur.device)
                if learned_edge_policy:
                    active_mask = torch.isfinite(p_cur).all(dim=-1)
                    edge_policy_stats["total_steps"] += 1
                    edge_policy_stats["active_agent_steps"] += int(active_mask.sum().item())
                    new_entry = new_peds_flag[..., t, :] > 0
                    edge_check_interval = max(
                        1, int(getattr(args, "interaction_state_check_interval", 1))
                    )
                    edge_check_due = ((t - t_start) % edge_check_interval) == 0
                    edge_max_age = max(1, int(getattr(args, "interaction_state_max_age", 8)))
                    force_edge_check = bool(new_entry.any().item())
                    if cached_context is not None:
                        force_edge_check = force_edge_check or bool(
                            (interaction_state_age >= edge_max_age - 1).any().item()
                        )
                    skip_edge_check = cached_context is not None and not (
                        edge_check_due or force_edge_check
                    )
                    if skip_edge_check:
                        current_self_feature = self_feature
                        current_goal_force = _model_destination_acceleration(
                            current_self_feature, self.tau
                        )
                        interaction_state_age = torch.where(
                            active_mask,
                            interaction_state_age + 1,
                            torch.zeros_like(interaction_state_age),
                        )
                        refresh_mask = torch.zeros_like(active_mask)
                        refresh_now = False
                        edge_policy_stats["skipped_check_steps"] += 1
                        edge_policy_stats["reused_steps"] += 1
                    else:
                        edge_policy_stats["edge_check_steps"] += 1
                        if self.interaction_state_updater is None:
                            raise RuntimeError("learned_edge_interaction_state requires interaction_state_checkpoint")
                        if p_cur.shape[0] != 1:
                            raise ValueError("learned_edge_interaction_state currently supports batch size one")

                        active_mask = torch.isfinite(p_cur).all(dim=-1)
                        (ped_features, obs_features, dest_features, near_ped_idx,
                         neigh_ped_mask, near_obstacle_idx, neigh_obs_mask) = ped.get_relative_features(
                            p_cur.unsqueeze(-3), v_cur.unsqueeze(-3), a_cur.unsqueeze(-3),
                            dest_cur.unsqueeze(-3), obstacles, args.topk_ped, args.sight_angle_ped,
                            args.dist_threshold_ped, args.topk_obs, args.sight_angle_obs,
                            args.dist_threshold_obs,
                        )
                        edge_geometry_ready = True
                        ped_features = ped_features.squeeze(1)
                        obs_features = obs_features.squeeze(1)
                        dest_features = dest_features.squeeze(1)
                        near_ped_idx = near_ped_idx.squeeze(1)
                        neigh_ped_mask = neigh_ped_mask.squeeze(1)
                        near_obstacle_idx = near_obstacle_idx.squeeze(1)
                        neigh_obs_mask = neigh_obs_mask.squeeze(1)
                        current_hist_v = self_feature[..., 2:-3]
                        current_self_feature = torch.cat(
                            (dest_features, current_hist_v, a_cur, desired_speed), dim=-1
                        )
                        curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)
                        full_context = (
                            curr.detach(), neigh_ped_mask.detach(), current_self_feature.detach(),
                            near_ped_idx.detach(), history_features.detach(), obstacles.detach(),
                            near_obstacle_idx.detach(), neigh_obs_mask.detach(),
                        )
                        current_goal_force = _model_destination_acceleration(
                            current_self_feature, self.tau
                        )

                        if cached_context is None:
                            cached_context = self.pre_model.encode_cached_context(
                                a_cur, beta, full_context, time_emb=feature_time_emb
                            )
                            cached_context = tuple(
                                value.detach() if value is not None else None
                                for value in cached_context
                            )
                            cached_interaction = (
                                cached_context[1] if len(cached_context) == 4 else cached_context[0]
                            )
                            cached_interaction_index = near_ped_idx.detach().clone()
                            cached_interaction_mask = neigh_ped_mask.detach().clone()
                            interaction_state_age = torch.zeros_like(active_mask, dtype=torch.long)
                            topology_change_streak = torch.zeros_like(active_mask, dtype=torch.long)
                            refresh_mask = active_mask
                            refresh_now = bool(active_mask.any().item())
                            edge_policy_stats["initial_refresh_steps"] += int(refresh_now)
                            edge_policy_stats["full_refresh_steps"] += int(refresh_now)
                            edge_policy_stats["full_refresh_agents"] += int(active_mask.sum().item())
                        else:
                            interaction_state_age = torch.where(
                                active_mask,
                                interaction_state_age + 1,
                                torch.zeros_like(interaction_state_age),
                            )
                            current_neighbor_mask = neigh_ped_mask.bool()
                            cached_neighbor_mask = cached_interaction_mask.bool()
                            same_neighbor = (
                                near_ped_idx.unsqueeze(-1)
                                == cached_interaction_index.unsqueeze(-2)
                            )
                            shared_neighbor = same_neighbor & (
                                current_neighbor_mask.unsqueeze(-1)
                                & cached_neighbor_mask.unsqueeze(-2)
                            )
                            shared_count = shared_neighbor.any(dim=-1).sum(dim=-1).float()
                            current_count = current_neighbor_mask.sum(dim=-1).float()
                            cached_count = cached_neighbor_mask.sum(dim=-1).float()
                            topology_turnover = 1.0 - (
                                shared_count / current_count.clamp_min(1.0)
                            )
                            presence_changed = (current_count > 0) != (cached_count > 0)
                            turnover_threshold = float(
                                getattr(args, "interaction_state_topology_turnover_threshold", 0.5)
                            )
                            topology_candidate = presence_changed | (
                                topology_turnover >= turnover_threshold
                            )
                            if not bool(getattr(args, "interaction_state_rebuild_on_topology", True)):
                                topology_candidate = torch.zeros_like(topology_candidate)
                            topology_patience = max(
                                1,
                                int(getattr(args, "interaction_state_topology_patience", 2)),
                            )
                            topology_change_streak = torch.where(
                                active_mask & topology_candidate,
                                topology_change_streak + 1,
                                torch.zeros_like(topology_change_streak),
                            )
                            topology_changed = topology_change_streak >= topology_patience
                            safe_neighbor_index = near_ped_idx.clamp_min(0).clamp_max(
                                cached_interaction.shape[1] - 1
                            )
                            neighbor_interaction = torch.gather(
                                cached_interaction.unsqueeze(1).expand(
                                    -1, cached_interaction.shape[1], -1, -1
                                ),
                                2,
                                safe_neighbor_index.unsqueeze(-1).expand(
                                    -1, -1, -1, cached_interaction.shape[-1]
                                ),
                            )
                            neighbor_interaction = torch.where(
                                neigh_ped_mask.bool().unsqueeze(-1),
                                neighbor_interaction,
                                torch.zeros_like(neighbor_interaction),
                            )
                            updated_interaction, _, risk = self.interaction_state_updater(
                                cached_interaction, current_self_feature, ped_features,
                                neigh_ped_mask, neighbor_interaction, interaction_state_age,
                            )
                            uncertainty = risk.squeeze(-1)
                            threshold = float(getattr(args, "interaction_state_uncertainty_threshold", 0.50))
                            max_age = int(getattr(args, "interaction_state_max_age", 8))
                            new_entry = new_peds_flag[..., t, :] > 0
                            risk_trigger = active_mask & (uncertainty >= threshold)
                            topology_trigger = active_mask & topology_changed
                            new_entry_trigger = active_mask & new_entry
                            age_trigger = active_mask & (interaction_state_age >= max_age)
                            edge_policy_stats["risk_evaluations"] += int(active_mask.sum().item())
                            edge_policy_stats["risk_positive_agents"] += int(risk_trigger.sum().item())
                            edge_policy_stats["risk_candidate_steps"] += int(risk_trigger.any().item())
                            configured_fraction = float(getattr(args, "interaction_state_risk_fraction", 0.0))
                            if configured_fraction > 0.0:
                                risk_fraction = risk_trigger.sum().float() / active_mask.sum().clamp_min(1).float()
                                risk_step_trigger = bool((risk_fraction >= configured_fraction).item())
                                risk_refresh_mask = active_mask if risk_step_trigger else torch.zeros_like(active_mask)
                            else:
                                risk_step_trigger = bool(risk_trigger.any().item())
                                risk_refresh_mask = risk_trigger
                            refresh_mask = active_mask & (
                                topology_trigger | new_entry_trigger | risk_refresh_mask | age_trigger
                            )
                            refresh_now = bool(refresh_mask.any().item())
                            if bool(risk_step_trigger):
                                edge_policy_stats["risk_refresh_steps"] += 1
                            edge_policy_stats["risk_refresh_agents"] += int(risk_refresh_mask.sum().item())
                            if bool(topology_candidate.any().item()):
                                edge_policy_stats["topology_candidate_steps"] += 1
                            edge_policy_stats["topology_turnover_sum"] += float(
                                topology_turnover[active_mask].sum().item()
                            )
                            edge_policy_stats["topology_turnover_count"] += int(active_mask.sum().item())
                            if bool(topology_trigger.any().item()):
                                edge_policy_stats["topology_refresh_steps"] += 1
                            edge_policy_stats["topology_refresh_agents"] += int(topology_trigger.sum().item())
                            if bool(new_entry_trigger.any().item()):
                                edge_policy_stats["new_entry_refresh_steps"] += 1
                            edge_policy_stats["new_entry_refresh_agents"] += int(new_entry_trigger.sum().item())
                            if bool(age_trigger.any().item()):
                                edge_policy_stats["age_refresh_steps"] += 1
                            edge_policy_stats["age_refresh_agents"] += int(age_trigger.sum().item())
                            if refresh_now:
                                use_local_refresh = bool(
                                    getattr(args, "interaction_state_local_refresh", False)
                                )
                                if use_local_refresh:
                                    dependency_layers = max(
                                        1, int(getattr(args, "interaction_state_dependency_layers", 2))
                                    )
                                    refreshed_context, source_count, local_edges, target_local = _local_encode_edge_context(
                                        self.pre_model, a_cur, beta, full_context, refresh_mask,
                                        dependency_layers, time_emb=feature_time_emb
                                    )
                                    if refreshed_context is None:
                                        raise RuntimeError("local edge refresh received an empty target mask")
                                    cached_context = _merge_edge_cached_context(
                                        cached_context, refreshed_context, target_local, refresh_mask
                                    )
                                    cached_context = tuple(
                                        value.detach() if value is not None else None
                                        for value in cached_context
                                    )
                                    cached_interaction = (
                                        cached_context[1] if len(cached_context) == 4 else cached_context[0]
                                    )
                                    cached_interaction_index = torch.where(
                                        refresh_mask.unsqueeze(-1),
                                        near_ped_idx, cached_interaction_index
                                    )
                                    cached_interaction_mask = torch.where(
                                        refresh_mask.unsqueeze(-1),
                                        neigh_ped_mask, cached_interaction_mask
                                    )
                                    interaction_state_age = torch.where(
                                        refresh_mask, torch.zeros_like(interaction_state_age), interaction_state_age
                                    )
                                    topology_change_streak = torch.where(
                                        refresh_mask, torch.zeros_like(topology_change_streak), topology_change_streak
                                    )
                                    edge_policy_stats["local_refresh_steps"] += 1
                                    edge_policy_stats["local_refresh_targets"] += int(refresh_mask.sum().item())
                                    edge_policy_stats["local_refresh_sources"] += source_count
                                    edge_policy_stats["local_refresh_edges"] += local_edges
                                else:
                                    cached_context = self.pre_model.encode_cached_context(
                                        a_cur, beta, full_context, time_emb=feature_time_emb
                                    )
                                    cached_context = tuple(
                                        value.detach() if value is not None else None
                                        for value in cached_context
                                    )
                                    cached_interaction = (
                                        cached_context[1] if len(cached_context) == 4 else cached_context[0]
                                    )
                                    cached_interaction_index = near_ped_idx.detach().clone()
                                    cached_interaction_mask = neigh_ped_mask.detach().clone()
                                    interaction_state_age = torch.where(
                                        active_mask, torch.zeros_like(interaction_state_age), interaction_state_age
                                    )
                                    topology_change_streak = torch.zeros_like(topology_change_streak)
                                    edge_policy_stats["global_refresh_steps"] += 1
                                    edge_policy_stats["full_refresh_steps"] += 1
                                    edge_policy_stats["full_refresh_agents"] += int(active_mask.sum().item())
                            else:
                                cached_interaction = updated_interaction.detach()
                                if len(cached_context) == 4:
                                    hist_embedded, _, obs_emb, _ = cached_context
                                    cached_context = (
                                        hist_embedded, cached_interaction, obs_emb,
                                        torch.cat((hist_embedded, cached_interaction, obs_emb), dim=-1)
                                        if obs_emb is not None else torch.cat((hist_embedded, cached_interaction), dim=-1)
                                    )
                                else:
                                    _, hist_embedded, _ = cached_context
                                    cached_context = (
                                        cached_interaction, hist_embedded,
                                        torch.cat((cached_interaction, hist_embedded), dim=-1)
                                    )
                                edge_policy_stats["reused_steps"] += 1
                                edge_policy_stats["state_update_steps"] += 1
                                edge_policy_stats["state_update_calls"] += int(active_mask.sum().item())

                    decode_context = (
                        None, None, current_self_feature, None, None, None, None, None
                    )
                    model_output = self.pre_model.decode_cached_context(
                        a_cur, beta, decode_context, cached_context,
                        time_emb=feature_time_emb, pred_acc_dest=current_goal_force,
                    )
                    a_next = model_output[0] if isinstance(model_output, tuple) else model_output
                elif feature_cache_policy:
                    active_mask = torch.isfinite(p_cur).all(dim=-1)
                    if getattr(self.config, "refresh_policy", "") == "error_budget_feature_sparse":
                        new_entry_mask = new_peds_flag[..., t, :] > 0
                        current_goal_force = _model_destination_acceleration(
                            self_feature, self.tau
                        )
                        refresh_controller.observe(t, p_cur, new_entry_mask)
                        refresh_mask, refresh_now = refresh_controller.error_budget_refresh_mask(
                            t, p_cur, v_cur, a_cur, current_goal_force,
                            new_entry_mask, near_ped_idx, neigh_ped_mask,
                        )
                    elif risk_feature_policy:
                        new_entry_mask = new_peds_flag[..., t, :] > 0
                        current_goal_force = _model_destination_acceleration(
                            self_feature, self.tau
                        )
                        refresh_controller.observe(t, p_cur, new_entry_mask)
                        refresh_mask, refresh_now = refresh_controller.risk_budget_refresh_mask(
                            t, p_cur, v_cur, a_cur, current_goal_force,
                            new_entry_mask, near_ped_idx, neigh_ped_mask,
                        )
                    else:
                        refresh_mask, refresh_now = refresh_controller.paper_refresh_mask(
                            t, active_mask
                        )
                        current_goal_force = _model_destination_acceleration(
                            self_feature, self.tau
                        )
                    if refresh_now:
                        geometry_mask = refresh_mask
                        if risk_feature_policy:
                            geometry_mask = TargetRefreshController.source_closure(
                                refresh_mask, near_ped_idx, neigh_ped_mask,
                                refresh_controller.dependency_layers,
                            )
                        (ped_features, obs_features, dest_features, near_ped_idx,
                         neigh_ped_mask, near_obstacle_idx, neigh_obs_mask,
                         geometry_count) = _refresh_target_geometry(
                            ped, p_cur, v_cur, a_cur, dest_cur, obstacles, geometry_mask,
                            ped_features, obs_features, dest_features, near_ped_idx,
                            neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
                        )
                        full_context = (
                            curr.detach(), neigh_ped_mask.detach(),
                            self_feature.detach(), near_ped_idx.detach(),
                            history_features.detach(), obstacles.detach(),
                            near_obstacle_idx.detach(), neigh_obs_mask.detach()
                        )
                        if local_feature_cache_policy:
                            local_inputs = build_local_inputs(
                                a_cur, beta, full_context, refresh_mask,
                                refresh_controller.dependency_layers
                            )
                            if local_inputs is None:
                                local_cached_context = None
                                source_count = 0
                                edge_count = 0
                            else:
                                (local_x, local_beta, local_context,
                                 target_local, source) = local_inputs
                                local_time_emb = feature_time_emb.index_select(1, source)
                                local_cached_context = self.pre_model.encode_cached_context(
                                    local_x, local_beta, local_context,
                                    time_emb=local_time_emb,
                                )
                                local_cached_context = tuple(
                                    value.detach() if value is not None else None
                                    for value in local_cached_context
                                )
                                target_index = torch.nonzero(
                                    refresh_mask[0], as_tuple=False
                                ).flatten()
                                if cached_context is None:
                                    cached_context = tuple(
                                        torch.zeros(
                                            (a_cur.shape[0], a_cur.shape[1], value.shape[-1]),
                                            dtype=value.dtype,
                                            device=value.device
                                        ) if value is not None else None
                                        for value in local_cached_context
                                    )
                                cached_context = tuple(
                                    full_value.index_copy(
                                        1, target_index,
                                        local_value.index_select(1, target_local)
                                    ) if full_value is not None and local_value is not None
                                    else full_value
                                    for full_value, local_value in zip(
                                        cached_context, local_cached_context
                                    )
                                )
                                source_count = int(source.numel())
                                edge_count = int(local_context[3].shape[-1] * source_count)
                        else:
                            cached_context = self.pre_model.encode_cached_context(
                                a_cur, beta, full_context
                            )
                            cached_context = tuple(
                                value.detach() if value is not None else None
                                for value in cached_context
                            )
                            source_count = int(refresh_mask.sum().item())
                            edge_count = int(near_ped_idx.shape[-1] * source_count)
                        refresh_controller.record_refresh(
                            t, p_cur, v_cur, a_cur, refresh_mask,
                            source_count, edge_count,
                            neigh_index=near_ped_idx, neigh_mask=neigh_ped_mask,
                            goal_force=current_goal_force if (
                                getattr(self.config, 'refresh_policy', '') == 'error_budget_feature_sparse'
                                or (risk_feature_policy and getattr(self.config, 'remember_goal', False))
                            ) else None,
                        )
                    active_index = torch.nonzero(
                      active_mask[0] if feature_cache_policy
                      else torch.isfinite(p_cur[0]).all(dim=-1),
                    as_tuple=False
                    ).flatten()
                    if sparse_decode_policy:
                        if active_index.numel() == 0:
                            a_next = torch.zeros_like(a_cur)
                        else:
                            active_context = (
                                None, None, self_feature[:, active_index], None,
                                None, None, None, None
                            )
                            active_cached_context = tuple(
                                value[:, active_index] if value is not None else None
                                for value in cached_context
                            )
                            active_time_emb = feature_time_emb.index_select(1, active_index)
                            active_dest_force = _model_destination_acceleration(
                                self_feature[:, active_index], self.tau
                            )
                            model_output = self.pre_model.decode_cached_context(
                                a_cur[:, active_index], beta, active_context,
                                active_cached_context,
                                time_emb=active_time_emb,
                                pred_acc_dest=active_dest_force,
                            )
                            active_output = (
                                model_output[0]
                                if isinstance(model_output, tuple)
                                else model_output
                            )
                            a_next = torch.zeros_like(a_cur)
                            a_next.index_copy_(1, active_index, active_output)
                    else:
                        model_output = self.pre_model.decode_cached_context(
                            a_cur, beta, full_context, cached_context,
                            time_emb=feature_time_emb,
                            pred_acc_dest=_model_destination_acceleration(
                                self_feature, self.tau
                            ),
                        )
                        a_next = model_output[0] if isinstance(model_output, tuple) else model_output
                elif target_policy:
                    refresh_controller.observe(
                        t, p_cur, new_peds_flag[..., t, :] > 0
                    )
                    refresh_mask = refresh_controller.target_refresh_mask(
                        t, p_cur, v_cur, a_cur, new_peds_flag[..., t, :] > 0,
                        near_ped_idx, neigh_ped_mask
                    )
                    if safe_target_policy:
                        pred_acc_dest_current = _destination_acceleration(self_feature, self.tau)
                        cache_empty = cached_interaction is None
                    else:
                        cache_empty = cached_a_next is None
                    if cache_empty:
                        refresh_mask = torch.isfinite(p_cur).all(dim=-1)
                    refresh_now = bool(refresh_mask.any().item())
                    if refresh_now:
                        if p_cur.shape[0] != 1:
                            refresh_mask = torch.isfinite(p_cur).all(dim=-1)
                            model_output = self.pre_model(
                                x=a_cur, beta=beta,
                                context=(curr.detach(), neigh_ped_mask.detach(),
                                         self_feature.detach(), near_ped_idx.detach(),
                                         history_features.detach(), obstacles.detach(),
                                         near_obstacle_idx.detach(), neigh_obs_mask.detach()),
                                nei_list=None, t=None
                            )
                            a_next_raw = model_output[0] if isinstance(model_output, tuple) else model_output
                            source_count = int(refresh_mask.shape[-1])
                            edge_count = int(near_ped_idx.shape[-1] * source_count)
                        else:
                            if safe_target_policy:
                                dependency_layers = refresh_controller.dependency_layers
                                for _ in range(2):
                                    source_mask = TargetRefreshController.source_closure(
                                        refresh_mask, near_ped_idx, neigh_ped_mask, dependency_layers
                                    )
                                    (ped_features, obs_features, dest_features, near_ped_idx,
                                     neigh_ped_mask, near_obstacle_idx, neigh_obs_mask,
                                     geometry_count) = _refresh_target_geometry(
                                        ped, p_cur, v_cur, a_cur, dest_cur, obstacles, source_mask,
                                        ped_features, obs_features, dest_features, near_ped_idx,
                                        neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
                                    )
                                model_output, source_count, edge_count = run_local_model(
                                    self.pre_model, a_cur, beta,
                                    (curr.detach(), neigh_ped_mask.detach(),
                                     self_feature.detach(), near_ped_idx.detach(),
                                     history_features.detach(), obstacles.detach(),
                                     near_obstacle_idx.detach(), neigh_obs_mask.detach()),
                                    refresh_mask, refresh_controller.dependency_layers
                                )
                                a_next_raw = model_output
                            elif getattr(self.config, "refresh_policy", "") == "paper_sparse":
                                # Match the paper method. Rebuild only active target rows,
                                # then run the original full-slot model on the cached layout.
                                (ped_features, obs_features, dest_features, near_ped_idx,
                                 neigh_ped_mask, near_obstacle_idx, neigh_obs_mask,
                                 geometry_count) = _refresh_target_geometry(
                                    ped, p_cur, v_cur, a_cur, dest_cur, obstacles, refresh_mask,
                                    ped_features, obs_features, dest_features, near_ped_idx,
                                    neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
                                )
                                model_output = self.pre_model(
                                    x=a_cur, beta=beta,
                                    context=(curr.detach(), neigh_ped_mask.detach(),
                                             self_feature.detach(), near_ped_idx.detach(),
                                             history_features.detach(), obstacles.detach(),
                                             near_obstacle_idx.detach(), neigh_obs_mask.detach()),
                                    nei_list=None, t=None
                                )
                                a_next_raw = model_output[0] if isinstance(model_output, tuple) else model_output
                                source_count = int(refresh_mask.sum().item())
                                edge_count = int(near_ped_idx.shape[-1] * source_count)
                            else:
                                (ped_features, obs_features, dest_features, near_ped_idx,
                                 neigh_ped_mask, near_obstacle_idx, neigh_obs_mask,
                                 geometry_count) = _refresh_target_geometry(
                                    ped, p_cur, v_cur, a_cur, dest_cur, obstacles, refresh_mask,
                                    ped_features, obs_features, dest_features, near_ped_idx,
                                    neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
                                )
                                model_output, source_count, edge_count = run_local_model(
                                    self.pre_model, a_cur, beta,
                                    (curr.detach(), neigh_ped_mask.detach(),
                                     self_feature.detach(), near_ped_idx.detach(),
                                     history_features.detach(), obstacles.detach(),
                                     near_obstacle_idx.detach(), neigh_obs_mask.detach()),
                                    refresh_mask, refresh_controller.dependency_layers
                                )
                                a_next_raw = model_output
                        if safe_target_policy:
                            if cached_interaction is None:
                                cached_interaction = torch.zeros_like(a_next_raw)
                            interaction = a_next_raw - pred_acc_dest_current
                            cached_interaction = torch.where(
                                refresh_mask.unsqueeze(-1), interaction.detach(), cached_interaction
                            )
                            a_next = cached_interaction + pred_acc_dest_current
                        else:
                            if cached_a_next is None:
                                cached_a_next = torch.zeros_like(a_next_raw)
                            cached_a_next = torch.where(
                                refresh_mask.unsqueeze(-1), a_next_raw.detach(), cached_a_next
                            )
                            a_next = cached_a_next
                        refresh_controller.record_refresh(
                            t, p_cur, v_cur, a_cur, refresh_mask, source_count, edge_count,
                            neigh_index=near_ped_idx, neigh_mask=neigh_ped_mask
                        )
                    else:
                        if safe_target_policy:
                            a_next = cached_interaction + pred_acc_dest_current
                        else:
                            a_next = cached_a_next
                else:
                    refresh_now = refresh_controller.should_refresh(
                        t, p_cur, v_cur, a_cur
                    )
                    if refresh_now or cached_a_next is None:
                        model_output = self.pre_model(x=a_cur,  # c, n, 2
                            beta=beta,
                            context=(curr.detach(),
                                     neigh_ped_mask.detach(),
                                     self_feature.detach(),
                                     near_ped_idx.detach(),
                                     history_features.detach(),
                                     obstacles.detach(),
                                     near_obstacle_idx.detach(),
                                     neigh_obs_mask.detach()),
                            nei_list=None,
                            t=None)
                        a_next = model_output[0] if isinstance(model_output, tuple) else model_output
                        cached_a_next = a_next.detach()
                        refresh_controller.record_refresh(t, p_cur, v_cur, a_cur)
                    else:
                        a_next = cached_a_next

                # print(a_next.sum())
                # if a_next[mask_p_[t]].max()>15 or a_next[mask_p_[t]].isnan().any():
                #     pdb.set_trace()
                # dest force part
                self_feature = self_feature
                if safe_target_policy:
                    pred_acc_dest = _model_destination_acceleration(self_feature, self.tau)
                else:
                    pred_acc_dest = _destination_acceleration(self_feature, self.tau)
                pred_acc_ped = a_next - pred_acc_dest
                if t < data.num_frames - 1:
                    dest_force_res[..., t + 1, :, :] = pred_acc_dest
                    ped_force_res[..., t + 1, :, :] = pred_acc_ped

                v_next = v_cur + a_cur * data.time_unit
                p_next = p_cur + v_cur * data.time_unit  # *c, n, 2
            elif self.config.esti_goal == 'pos':
                raise NotImplementedError
                # if self.config.history_dim==6:
                #     p_next = self.diffusion.sample(history_features.unsqueeze(0), dest_features.unsqueeze(0))
                # elif self.config.history_dim==2:
                #     p_next = self.diffusion.sample(history_features[...,:2].unsqueeze(0), dest_features.unsqueeze(0))
                #     v_next = v_cur
                #     a_next = a_cur

            # update destination & mask_p
            out_of_bound = torch.tensor(float('nan'), device=args.device)
            dis_to_dest = torch.norm(p_cur - dest_cur, p=2, dim=-1)
            dest_idx_cur[dis_to_dest < 0.5] += 1  # *c, n
            # TODO: currently don't delete?
            p_next[dest_idx_cur > dest_num - 1, :] = out_of_bound  # destination arrived

            dest_idx_cur[dest_idx_cur > dest_num - 1] -= 1
            dest_idx_cur_ = dest_idx_cur.unsqueeze(-2).unsqueeze(-1)  # *c, 1, n, 1
            dest_idx_cur_ = dest_idx_cur_.repeat(*([1] * (dest_idx_cur_.dim() - 1) + [2]))
            dest_cur = torch.gather(waypoints, -3, dest_idx_cur_).squeeze(1)  # *c, n, 2

            # update everyone's state
            p_cur = p_next  # *c, n, 2
            v_cur = v_next
            a_cur = a_next
            # curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)
            # update hist_v
            hist_v = self_feature[..., :, 2:-3]  # *c, n, 2*x
            hist_v[..., :, :-2] = hist_v[..., :, 2:]
            hist_v[..., :, -2:] = v_cur

            # add newly joined pedestrians
            if t < data.num_frames - 1:
                new_idx = observation[..., t + 1, :]  # c, n
                if torch.sum(new_idx) > 0:
                    p_cur[new_idx == 1] = data.position[..., t + 1, :, :][new_idx == 1, :]
                    v_cur[new_idx == 1] = data.velocity[..., t + 1, :, :][new_idx == 1, :]
                    a_cur[new_idx == 1] = data.acceleration[..., t + 1, :, :][new_idx == 1, :]
                    dest_cur[new_idx == 1] = data.destination[..., t + 1, :, :][new_idx == 1, :]
                    dest_idx_cur[new_idx == 1] = data.dest_idx[..., t + 1, :][new_idx == 1]

                    # update hist_v
                    hist_v[new_idx == 1] = data.self_features[..., t + 1, :, 2:-3][new_idx == 1]

            curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)  # *c, N, 6

            # update hist_features
            if self.config.esti_goal == 'acce':
                history_features[..., :-1, :] = history_features[..., 1:, :].clone()  # history_features: n, len, 6
                history_features[..., -1, :2] = p_cur.clone()
                history_features[..., -1, 2:4] = v_cur.clone()
                history_features[..., -1, 4:6] = a_cur.clone()
                history_features = clear_nan(history_features)

            elif self.config.esti_goal == 'pos':
                if self.config.history_dim == 2:
                    history_features[..., :-1, :] = history_features[:, 1:, :].clone()  # history_features: n, len, 6
                    history_features[..., -1, :2] = p_cur.clone()

            # Rebuild geometry only when the neural model refreshes. Between
            # refreshes the cached model output does not consume these tensors.
            if self.config.esti_goal == 'acce':
                if refresh_now and not target_policy and not edge_geometry_ready:
                    ped_features, obs_features, dest_features, \
                        near_ped_idx, neigh_ped_mask, near_obstacle_idx, neigh_obs_mask = ped.get_relative_features(
                        p_cur.unsqueeze(-3), v_cur.unsqueeze(-3), a_cur.unsqueeze(-3),
                        dest_cur.unsqueeze(-3), obstacles, args.topk_ped, args.sight_angle_ped,
                        args.dist_threshold_ped, args.topk_obs,
                        args.sight_angle_obs, args.dist_threshold_obs)
                    ped_features = ped_features.squeeze(1)
                    obs_features = obs_features.squeeze(1)
                    dest_features = dest_features.squeeze(1)
                    near_ped_idx = near_ped_idx.squeeze(1)
                    neigh_ped_mask = neigh_ped_mask.squeeze(1)
                    near_obstacle_idx = near_obstacle_idx.squeeze(1)
                    neigh_obs_mask = neigh_obs_mask.squeeze(1)
                else:
                    dest_features = dest_cur - p_cur
                    dest_features[dest_features.isnan()] = 0.

                self_feature = torch.cat((dest_features, hist_v, a_cur, desired_speed), dim=-1)
            elif self.config.esti_goal == 'pos':
                raise NotImplementedError
                dest_features = dest_cur - p_cur
                dest_features[dest_features.isnan()] = 0.

        output = RawData(p_res.squeeze(0), v_res.squeeze(0), a_res.squeeze(0), destination.squeeze(0), destination.squeeze(0), obstacles.squeeze(0),
                              mask_p_new.squeeze(0), meta_data=data.meta_data)
        if edge_policy_stats is not None:
            total_steps = edge_policy_stats["total_steps"]
            active_agent_steps = edge_policy_stats["active_agent_steps"]
            refresh_calls = (
                edge_policy_stats["full_refresh_steps"]
                + edge_policy_stats["local_refresh_steps"]
            )
            edge_policy_stats["model_calls"] = refresh_calls
            edge_policy_stats["model_call_ratio"] = (
                refresh_calls / total_steps if total_steps else 0.0
            )
            edge_policy_stats["effective_source_nodes"] = (
                edge_policy_stats["full_refresh_agents"]
                + edge_policy_stats["local_refresh_sources"]
            )
            edge_policy_stats["reuse_ratio"] = (
                edge_policy_stats["reused_steps"] / total_steps if total_steps else 0.0
            )
            edge_policy_stats["risk_positive_rate"] = (
                edge_policy_stats["risk_positive_agents"] / edge_policy_stats["risk_evaluations"]
                if edge_policy_stats["risk_evaluations"] else 0.0
            )
            self.last_refresh_stats = edge_policy_stats
        else:
            self.last_refresh_stats = refresh_controller.summary()
        return output, dest_force_res, ped_force_res

    def init_optimizers(self, main_optimizer):
        """初始化解耦训练的优化器"""
        # 轨迹网络优化器 (继承主优化器配置)
        self.opt_traj = type(main_optimizer)(
            [
                {'params': self.pre_model.parameters()},  # 原有加速度网络

            ],
            **{k: v for k, v in main_optimizer.defaults.items()}
        )

        # 物理网络优化器 (更小的学习率)
        if self.config.fused_v:
            self.opt_physics = type(main_optimizer)(
                [
                    {'params': self.odefunc.phys_net.parameters()},
                    {'params': self.odefunc.fusion_net.parameters()},
                    {'params': [self.odefunc.temperature]},  # 温度参数
                    {'params': self.odefunc.node_w},  # 动态图参数
                    {'params': self.odefunc.node_b}
                ],
                lr=main_optimizer.defaults['lr'] * 0.5,
                **{k: v for k, v in main_optimizer.defaults.items() if k != 'lr'}
            )
        else:
            self.opt_physics = type(main_optimizer)(
                [
                    {'params': [self.odefunc.temperature]},  # 温度参数
                    {'params': self.odefunc.node_w},  # 动态图参数
                    {'params': self.odefunc.node_b}
                ],
                lr=main_optimizer.defaults['lr'] * 0.5,
                **{k: v for k, v in main_optimizer.defaults.items() if k != 'lr'}
            )

class DensityODE_post(nn.Module, Pedestrians):
    def __init__(self, model, t_len, grid_size, min_x, min_y, grid_rows, grid_cols, topk_ped,
                 sight_angle_ped, dist_threshold_ped, topk_obs, sight_angle_obs, dist_threshold_obs, esti_goal):
        super().__init__()
        self.t_len = t_len

        nodes = grid_rows * grid_cols
        self.nodes = nodes + 1

        self.model = model
        self.topk_ped = topk_ped
        self.sight_angle_ped = sight_angle_ped
        self.dist_threshold_ped = dist_threshold_ped
        self.topk_obs = topk_obs
        self.sight_angle_obs = sight_angle_obs
        self.dist_threshold_obs = dist_threshold_obs
        self.esti_goal = esti_goal

        self.embed_dim = 10  # 可以调整这个维度
        self.node_w = nn.Parameter(torch.randn(self.nodes, self.embed_dim) * 0.01)
        self.node_b = nn.Parameter(torch.randn(self.nodes, self.embed_dim) * 0.01)
        self.temperature = nn.Parameter(torch.tensor(1.0))

        self.min_x = min_x
        self.min_y = min_y
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.grid_size = grid_size

        self.register_buffer('grid_centers', self._precompute_grid_centers())

        self.phys_net = PhysicalVelocityNet(
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            embed_dim=16
        )
        self.fusion_net = VelocityFusion(embed_dim=8)

    def compute_fused_velocity(self, positions, rho, v_traj):
        """解耦速度计算核心方法"""
        B, N, _ = positions.shape

        # 2. 物理速度场 (宏观)
        v_phys_field = self.phys_net(rho)  # [B, grid_rows, grid_cols, 2]

        # 3. 物理场插值到个体位置
        nan_mask = positions.isnan().any(dim=-1, keepdim=True)  # [B, N, 1]
        positions_valid = positions.clone()
        positions_valid = torch.where(nan_mask.expand_as(positions_valid),
                                      torch.full_like(positions_valid, -10.0),
                                      positions_valid)  # 用 -10 替换 NaN

        grid_coords = (positions_valid - torch.tensor([self.min_x, self.min_y], device=positions.device))
        grid_coords = (grid_coords / self.grid_size).clamp(0, 1) * 2 - 1  # 归一化到[-1,1]

        v_phys = F.grid_sample(
            v_phys_field.permute(0, 3, 1, 2),  # [B, 2, H, W]
            grid_coords.unsqueeze(2),  # [B, N, 1, 2]
            align_corners=False,
            mode='bilinear'
        ).squeeze(3).permute(0, 2, 1)  # [B, N, 2]

        # 4. 动态融合 (基于局部密度)
        alpha = self.fusion_net(rho)  # [B, grid_rows, grid_cols, 1]
        alpha_sampled = F.grid_sample(
            alpha.permute(0, 3, 1, 2),
            grid_coords.unsqueeze(2),
            align_corners=False
        ).squeeze([2, 3])  # [B, N, 1]
        alpha_sampled = alpha_sampled.permute(0, 2, 1)

        # 用 torch.where 替代直接赋值，保持梯度
        v_phys = torch.where(nan_mask.expand_as(v_phys), torch.zeros_like(v_phys), v_phys)
        v_traj = torch.where(nan_mask.expand_as(v_traj), torch.zeros_like(v_traj), v_traj)
        alpha_sampled = torch.where(nan_mask, torch.zeros_like(alpha_sampled), alpha_sampled)

        return alpha_sampled * v_phys + (1 - alpha_sampled) * v_traj

    def _precompute_grid_centers(self):
        """预计算所有真实格子的中心坐标"""
        cols = torch.arange(self.grid_cols, dtype=torch.float32, device=self.node_w.device) + 0.5
        rows = torch.arange(self.grid_rows, dtype=torch.float32, device=self.node_w.device) + 0.5
        grid_x = cols * self.grid_size + self.min_x
        grid_y = rows * self.grid_size + self.min_y
        centers = torch.stack(torch.meshgrid(grid_x, grid_y, indexing='xy'), dim=-1)  # [grid_rows, grid_cols, 2]
        return centers

    def set_data(self, data: RawData):

        self.rho_pred = []
        self.data = data

        self.position = self.data.position
        self.velocity = self.data.velocity
        self.acceleration = self.data.acceleration
        self.rho_pred = torch.zeros_like(self.position)


        self.time_unit = data.time_unit
    def position_to_grid_probs(self, coords: torch.Tensor) -> torch.Tensor:
        """可微分的格子分配，返回每个坐标属于每个格子的概率"""

        B, ped = coords.shape[:2]
        device = coords.device

        # 分离坐标并检测NaN
        x, y = coords[..., 0], coords[..., 1]
        nan_mask = torch.isnan(x) | torch.isnan(y)
        valid_mask = ~nan_mask

        # 初始化概率张量 (包含虚拟格子)
        total_grids = self.grid_rows * self.grid_cols + 1
        probs = torch.zeros(B, ped, total_grids, device=device)

        # 处理有效坐标 (软分配)
        if valid_mask.any():
            valid_coords = coords[valid_mask]  # [N_valid, 2]

            # 计算到所有真实格子的距离 (向量化)
            dist = valid_coords.unsqueeze(1) - self.grid_centers.view(-1, 2)  # [N_valid, grid_rows*grid_cols, 2]
            dist_norm = torch.norm(dist, dim=-1)  # [N_valid, grid_rows*grid_cols]

            # 稳定的概率计算
            logits = -dist_norm.pow(2) * torch.clamp(self.temperature, min=1e-3, max=1e3)
            valid_probs = torch.softmax(logits, dim=-1)  # [N_valid, grid_rows*grid_cols]

            # 填充到结果张量 (不填充虚拟格子部分)
            batch_idx, ped_idx = torch.where(valid_mask)
            probs[batch_idx, ped_idx, :-1] = valid_probs[torch.arange(len(batch_idx))]

        # 处理NaN坐标 (硬分配)
        batch_idx, ped_idx = torch.where(nan_mask)
        probs[batch_idx, ped_idx, -1] = 1.0

        # 数值稳定性检查
        assert not torch.isnan(probs).any(), "Probability contains NaN!"
        return probs

    def grid_to_rho(self, grid_probs: torch.Tensor) -> torch.Tensor:
        """可微分的密度计算"""
        # grid_probs: [B, ped, grid_rows*grid_cols+1]
        # 对每个batch，将行人概率分布聚合到格子上
        # rho = grid_probs.sum(dim=1)  # [B, grid_rows*grid_cols+1]
        # rho = rho[..., :-1]  # 去掉虚拟格子
        # return rho.view(-1, self.grid_rows, self.grid_cols)
        real_grid_probs = grid_probs[..., :-1]  # [B, ped, grid_rows*grid_cols]
        rho = real_grid_probs.sum(dim=1)  # [B, grid_rows*grid_cols]
        return rho.view(-1, self.grid_rows, self.grid_cols)


    def forward(self, t, rho):
        B, row, col = rho.shape
        assert row == self.grid_rows and col == self.grid_cols

        t_index = (t).long()

        # 使用可微分的位置到格子分配
        grid_probs_next = self.position_to_grid_probs(self.position[..., t_index + 1, :, :])
        pred_rho = self.grid_to_rho(grid_probs_next)


        # 1. 数据准备
        B, ped = self.velocity[..., t_index, :, :].shape[:2]

        # 获取当前和下一时刻的格子概率分布
        senders_in_probs = self.position_to_grid_probs(self.position[..., t_index, :, :])  # [B, ped, nodes]
        receivers_in_probs = grid_probs_next  # [B, ped, nodes]

        # 计算位置last的格子分布
        position_last = self.position[..., t_index + 1, :, :] + self.velocity[..., t_index + 1, :, :] * self.time_unit
        senders_out_probs = receivers_in_probs
        receivers_out_probs = self.position_to_grid_probs(position_last)

        # 获取嵌入向量
        w_emb = self.node_w[:-1]  # [nodes, embed_dim]
        b_emb = self.node_b[:-1] # [nodes, embed_dim]

        # 计算加权平均的嵌入向量
        w_in_senders = torch.einsum('bpn,nd->bpd', senders_in_probs[..., :-1], w_emb)  # [B, ped, embed_dim]
        w_in_receivers = torch.einsum('bpn,nd->bpd', receivers_in_probs[..., :-1], w_emb)
        b_in_senders = torch.einsum('bpn,nd->bpd', senders_in_probs[..., :-1], b_emb)
        b_in_receivers = torch.einsum('bpn,nd->bpd', receivers_in_probs[..., :-1], b_emb)

        v_in = torch.norm(self.velocity[..., t_index, :, :], dim=-1)  # [B, ped]

        # 计算流入量
        w_in = torch.einsum('bpd,bpd->bp', w_in_senders, w_in_receivers)  # [B, ped]
        b_in = torch.einsum('bpd,bpd->bp', b_in_senders, b_in_receivers)  # [B, ped]
        inflow = (w_in * v_in + b_in)  # [B, ped]

        # 计算rho的加权聚合
        rho_ext = torch.cat([rho.view(B, -1), torch.zeros((B, 1), device=rho.device)], dim=-1)  # [B, nodes]
        rho_senders = torch.einsum('bpn,bn->bp', senders_in_probs, rho_ext)  # [B, ped]

        weighted_inflow = inflow * rho_senders  # [B, ped]

        # 使用概率分布进行聚合
        inflows = torch.einsum('bp,bpn->bn', weighted_inflow, receivers_in_probs[..., :-1])  # [B, nodes]

        # 计算流出量
        w_senders_out = torch.einsum('bpn,nd->bpd', senders_out_probs[..., :-1], w_emb)
        w_receivers_out = torch.einsum('bpn,nd->bpd', receivers_out_probs[..., :-1], w_emb)
        b_senders_out = torch.einsum('bpn,nd->bpd', senders_out_probs[..., :-1], b_emb)
        b_receivers_out = torch.einsum('bpn,nd->bpd', receivers_out_probs[..., :-1], b_emb)

        v_out = torch.norm(self.velocity[..., t_index + 1, :, :], dim=-1)  # [B, ped]

        w_out = torch.einsum('bpd,bpd->bp', w_senders_out, w_receivers_out)
        b_out = torch.einsum('bpd,bpd->bp', b_senders_out, b_receivers_out)
        outflow = (w_out * v_out + b_out)  # [B, ped]

        # 使用概率分布进行聚合
        outflows = torch.einsum('bp,bpn->bn', outflow, senders_out_probs[..., :-1])  # [B, nodes]
        pred_rho = pred_rho.view(B, -1)  # [B, nodes]
        outflows = outflows * pred_rho
        # 计算净流量
        flows = inflows - outflows # 去掉虚拟格子

        return flows.view_as(rho)

class DiffeqSolve_post(nn.Module):
    def __init__(self, odefunc, method, odeint_rtol=1e-4, odeint_atol=1e-5):
        nn.Module.__init__(self)

        self.ode_method = method
        self.odefunc = odefunc

        self.rtol = odeint_rtol
        self.atol = odeint_atol

    def forward(self, first_point, time_steps_to_predict):
        ode_pred_rho = odeint(self.odefunc,
                              first_point,
                              time_steps_to_predict,
                              rtol=self.rtol,
                              atol=self.atol,
                              method=self.ode_method)

        ode_pred_rho = ode_pred_rho.permute(1, 0, 2, 3)  # 调整维度顺序为 (batch_size, time_steps, rows, cols)

        return ode_pred_rho[:, 1:, ...]

class CoupledModel_post(nn.Module):
    def __init__(self, config):
        super().__init__()

        ST_net = getattr(diffusion, config.diffnet)
        self.pre_model = ST_net(config)
        # self.load_model(config.model_dir)
        self.horizon = config.valid_steps - 1
        self.config = config

        # 时间参数
        self.ode_method = config.ode_method
        self.atol = config.odeint_atol
        self.rtol = config.odeint_rtol
        self.grid_size = config.grid_size
        self.min_x = config.min_x
        self.min_y = config.min_y
        self.grid_rows = config.grid_rows
        self.grid_cols = config.grid_cols

        if 'ucy' in config.data_dict_path:
            self.tau = 5 / 6
        else:
            self.tau = 2

        self.odefunc = DensityODE_post(self.pre_model, config.valid_steps, self.grid_size,
                                  self.min_x, self.min_y, self.grid_rows, self.grid_cols, self.config.topk_ped,
                                  self.config.sight_angle_ped,
                                  self.config.dist_threshold_ped, self.config.topk_obs,
                                  self.config.sight_angle_obs, self.config.dist_threshold_obs, self.config.esti_goal)

        self.diffeq_solver = DiffeqSolve_post(self.odefunc,
                                          self.ode_method,
                                          odeint_rtol=self.rtol,
                                          odeint_atol=self.atol)

    def forward(self, batch, lam_1=1.0, lam_2=1.0):
        time_steps_to_predict = torch.arange(start=0, end=self.horizon + 1, step=1).float().to(batch.labels.device)
        # time_steps_to_predict = time_steps_to_predict / len(time_steps_to_predict)
        self.odefunc.set_data(batch)
        position_start = batch.labels[..., 0, :, :2]
        grid = self.odefunc.position_to_grid_probs(position_start)
        first_point = self.odefunc.grid_to_rho(grid)
        ode_pred_rho = self.diffeq_solver(first_point, time_steps_to_predict)

        rho_lable = self.odefunc.position_to_grid_probs(
            batch.labels[..., 1:, :, :2].reshape(-1, *position_start.shape[1:]))
        rho_lable = self.odefunc.grid_to_rho(rho_lable)
        rho_lable = rho_lable.view(position_start.shape[0], self.horizon, self.grid_rows, self.grid_cols)

        loss_ode_rho = F.mse_loss(ode_pred_rho, rho_lable)
        loss = torch.tensor(0.0, device=batch.labels.device)  # 初始化损失为0
        loss_nn_rho = torch.tensor(0.0, device=batch.labels.device)
        loss_nn_a = torch.tensor(0.0, device=batch.labels.device)
        loss_nn_position = torch.tensor(0.0, device=batch.labels.device)
        loss_ode_nn_rho = torch.tensor(0.0, device=batch.labels.device)
        return {
            'loss': loss,
            'loss_nn_rho': loss_nn_rho,
            'loss_nn_a': loss_nn_a,
            'loss_nn_position': loss_nn_position,
            'loss_ode_rho': loss_ode_rho,
            'loss_ode_nn_rho': loss_ode_nn_rho
        }

    def load_model(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path {model_path} does not exist.")
        data = torch.load(str(f'{model_path}/model-best.pt'))
        self.pre_model.load_state_dict(data['model'])
        print(f"prediction Model loaded from {model_path} successfully.")


    def init_optimizers(self, main_optimizer):
        """初始化解耦训练的优化器"""
        # 轨迹网络优化器 (继承主优化器配置)
        self.opt_traj = type(main_optimizer)(
            [
                {'params': self.pre_model.parameters()},  # 原有加速度网络

            ],
            **{k: v for k, v in main_optimizer.defaults.items()}
        )

        # 物理网络优化器 (更小的学习率)
        self.opt_physics = type(main_optimizer)(
            [
                {'params': self.odefunc.phys_net.parameters()},
                {'params': self.odefunc.fusion_net.parameters()},
                {'params': [self.odefunc.temperature]},  # 温度参数
                {'params': self.odefunc.node_w},  # 动态图参数
                {'params': self.odefunc.node_b}
            ],
            lr=main_optimizer.defaults['lr'] * 0.5,
            **{k: v for k, v in main_optimizer.defaults.items() if k != 'lr'}
        )

class PreModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        ST_net = getattr(diffusion, config.diffnet)
        self.pre_model = ST_net(config)
        if 'ucy' in config.data_dict_path:
            self.tau=5/6
        else:
            self.tau=2


    def forward(self, batch):
        a_cur = batch.acceleration[..., 0, :, :]
        p_cur = batch.position[..., 0, :, :]
        v_cur = batch.velocity[..., 0, :, :]
        curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)
        neigh_ped_mask = batch.neigh_ped_mask[..., 0, :, :]
        self_features = batch.self_features[..., 0, :, :]
        near_ped_idx = batch.near_ped_idx[..., 0, :, :]
        history_features = batch.self_hist_features[..., 0, :, :, :]
        history_features = clear_nan(history_features)
        near_obstacle_idx = batch.near_obstacle_idx[..., 0, :, :]
        obstacles = batch.obstacles.unsqueeze(0).repeat(near_obstacle_idx.shape[0], 1, 1)

        neigh_obs_mask = batch.neigh_obs_mask[..., 0, :, :]
        beta = 0.  # 归一化时间
        device = p_cur.device
        beta = torch.full((a_cur.shape[0],), beta, device=device)
        a_next = self.pre_model(x=a_cur,  # c, n, 2
                            beta=beta,
                            context=(curr.detach(),
                                     neigh_ped_mask.detach(),
                                     self_features.detach(),
                                     near_ped_idx.detach(),
                                     history_features.detach(),
                                     obstacles.detach(),
                                     near_obstacle_idx.detach(),
                                     neigh_obs_mask.detach()),
                            nei_list=None,
                            t=None)  # chec**

        a_true = batch.acceleration[..., 1, :, :]  # *c, n, 2
        a_next[batch.mask_a_pred[..., 1, :] == 0] = 0.  # *c, n, 2
        loss = F.mse_loss(a_next, a_true)
        return loss


    def simulate(self, data, t_start=0):
        args = self.config
        # if load_model:
        #     self.load_model(args, set_model=False, finetune_flag=self.finetune_flag)
        ped = Pedestrians()
        destination = data.destination
        waypoints = data.waypoints
        obstacles = data.obstacles
        mask_p_ = data.mask_p_pred.clone().long()  # *c, t, n

        desired_speed = data.self_features[..., t_start, :, -1].unsqueeze(-1)  # *c, n, 1

        if self.config.esti_goal == 'acce':
            history_features = data.self_hist_features[..., t_start, :, :, :]
            history_features = clear_nan(history_features)
        elif self.config.esti_goal == 'pos':
            raise NotImplementedError
            # hist_pos = data.self_hist_features[...,t_start, :, :, :2]
            # hist_vel = torch.zeros_like(hist_pos, device=hist_pos.device)
            # hist_acce = torch.zeros_like(hist_pos, device=hist_pos.device)
            # hist_vel[:,1:,:] = data.self_hist_features[...,t_start, :, :-1, 2:4]
            # hist_acce[:,2:,:] = data.self_hist_features[...,t_start, :, :-2, 4:6]
            # history_features = torch.cat((hist_pos, hist_vel, hist_acce), dim=-1)
            # history_features = clear_nan(history_features)
        ped_features = data.ped_features[..., t_start, :, :, :]
        obs_features = data.obs_features[..., t_start, :, :, :]
        self_feature = data.self_features[..., t_start, :, :]

        near_ped_idx = data.near_ped_idx[..., t_start, :, :]
        neigh_ped_mask = data.neigh_ped_mask[..., t_start, :, :]
        near_obstacle_idx = data.near_obstacle_idx[..., t_start, :, :]
        neigh_obs_mask = data.neigh_obs_mask[..., t_start, :, :]

        a_cur = data.acceleration[..., t_start, :, :]  # *c, N, 2
        v_cur = data.velocity[..., t_start, :, :]  # *c, N, 2
        p_cur = data.position[..., t_start, :, :]  # *c, N, 2
        curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)  # *c, N, 6
        dest_cur = data.destination[..., t_start, :, :]  # *c, N, 2
        dest_features = dest_cur - p_cur
        dest_features[dest_features.isnan()] = 0.
        dest_idx_cur = data.dest_idx[..., t_start, :]  # *c, N
        dest_num = data.dest_num

        p_res = torch.zeros(data.position.shape, device=args.device)  # *c, t, n, 2
        v_res = torch.zeros(data.velocity.shape, device=args.device)  # *c, t, n, 2
        a_res = torch.zeros(data.acceleration.shape, device=args.device)  # *c, t, n, 2
        dest_force_res = torch.zeros(data.acceleration.shape, device=args.device)
        ped_force_res = torch.zeros(data.acceleration.shape, device=args.device)

        p_res[..., :t_start + 1, :, :] = data.position[..., :t_start + 1, :, :]
        v_res[..., :t_start + 1, :, :] = data.velocity[..., :t_start + 1, :, :]
        a_res[..., :t_start + 1, :, :] = data.acceleration[..., :t_start + 1, :, :]

        mask_p_new = torch.zeros(mask_p_.shape, device=mask_p_.device)
        mask_p_new[..., :t_start + 1, :] = data.mask_p[..., :t_start + 1, :].long()

        new_peds_flag = _new_pedestrian_flags(data)  # c, t, n
        observation = _observation_flags(data, self.config, new_peds_flag)
        target_policy = _is_target_policy(self.config)
        risk_feature_policy = getattr(self.config, "refresh_policy", "") in {
            "risk_budget_feature_sparse", "risk_budget_global_feature_sparse"
        }
        global_risk_feature_policy = getattr(self.config, "refresh_policy", "") == "risk_budget_global_feature_sparse"
        if target_policy:
            refresh_controller = TargetRefreshController.from_config(self.config, device=p_cur.device)
        else:
            refresh_controller = RefreshController.from_config(self.config, device=p_cur.device)
        cached_a_next = None
        cached_context = None
        feature_time_emb = None
        if risk_feature_policy:
            feature_time_emb = torch.zeros(
                (p_cur.shape[0], p_cur.shape[1], 3),
                dtype=p_cur.dtype,
                device=p_cur.device,
            )
            feature_time_emb[..., 2] = 1

        for t in tqdm(range(t_start, data.num_frames)):
            p_res[..., t, :, :] = p_cur
            v_res[..., t, :, :] = v_cur
            a_res[..., t, :, :] = a_cur
            # mask_p_new[..., t, ~p_cur[:, 0].isnan()] = 1
            mask_p_new[..., t, :][~p_cur[..., 0].isnan()] = 1

            # a_next = self.diffusion.sample(*state_features)[0]
            if self.config.esti_goal == 'acce':
                beta = 0.  # 归一化时间
                beta = torch.full((p_cur.shape[0],), beta, device=p_cur.device)
                refresh_controller.observe(
                    t, p_cur, new_peds_flag[..., t, :] > 0
                )
                if risk_feature_policy:
                    active_mask = torch.isfinite(p_cur).all(dim=-1)
                    new_entry_mask = new_peds_flag[..., t, :] > 0
                    current_goal_force = _model_destination_acceleration(
                        self_feature, self.tau
                    )
                    refresh_mask, refresh_now = refresh_controller.risk_budget_refresh_mask(
                        t, p_cur, v_cur, a_cur, current_goal_force,
                        new_entry_mask, near_ped_idx, neigh_ped_mask,
                    )
                    if refresh_now:
                        if global_risk_feature_policy:
                            geometry_mask = refresh_mask
                        else:
                            geometry_mask = TargetRefreshController.source_closure(
                                refresh_mask, near_ped_idx, neigh_ped_mask,
                                refresh_controller.dependency_layers,
                            )
                        (ped_features, obs_features, dest_features, near_ped_idx,
                         neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, _) = _refresh_target_geometry(
                            ped, p_cur, v_cur, a_cur, dest_cur, obstacles, geometry_mask,
                            ped_features, obs_features, dest_features, near_ped_idx,
                            neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
                        )
                        full_context = (
                            curr.detach(), neigh_ped_mask.detach(),
                            self_feature.detach(), near_ped_idx.detach(),
                            history_features.detach(), obstacles.detach(),
                            near_obstacle_idx.detach(), neigh_obs_mask.detach()
                        )
                        if global_risk_feature_policy:
                            cached_context = self.pre_model.encode_cached_context(
                                a_cur, beta, full_context, time_emb=feature_time_emb
                            )
                            cached_context = tuple(
                                value.detach() if value is not None else None
                                for value in cached_context
                            )
                            source_count = int(refresh_mask.sum().item())
                            edge_count = int(near_ped_idx.shape[-1] * source_count)
                        else:
                            local_inputs = build_local_inputs(
                                a_cur, beta, full_context, refresh_mask,
                                refresh_controller.dependency_layers
                            )
                            if local_inputs is None:
                                local_cached_context = None
                                source_count = 0
                                edge_count = 0
                            else:
                                (local_x, local_beta, local_context,
                                 target_local, source) = local_inputs
                                local_time_emb = feature_time_emb.index_select(1, source)
                                local_cached_context = self.pre_model.encode_cached_context(
                                    local_x, local_beta, local_context,
                                    time_emb=local_time_emb,
                                )
                                local_cached_context = tuple(
                                    value.detach() if value is not None else None
                                    for value in local_cached_context
                                )
                                target_index = torch.nonzero(
                                    refresh_mask[0], as_tuple=False
                                ).flatten()
                                if cached_context is None:
                                    cached_context = tuple(
                                        torch.zeros(
                                            (a_cur.shape[0], a_cur.shape[1], value.shape[-1]),
                                            dtype=value.dtype,
                                            device=value.device,
                                        ) if value is not None else None
                                        for value in local_cached_context
                                    )
                                cached_context = tuple(
                                    full_value.index_copy(
                                        1, target_index,
                                        local_value.index_select(1, target_local)
                                    ) if full_value is not None and local_value is not None
                                    else full_value
                                    for full_value, local_value in zip(
                                        cached_context, local_cached_context
                                    )
                                )
                                source_count = int(source.numel())
                                edge_count = int(local_context[3].shape[-1] * source.numel())
                        refresh_controller.record_refresh(
                            t, p_cur, v_cur, a_cur, refresh_mask,
                            source_count, edge_count,
                            neigh_index=near_ped_idx, neigh_mask=neigh_ped_mask,
                            goal_force=current_goal_force,
                        )
                    decode_context = (
                        None, None, self_feature, None, None, None, None, None
                    )
                    if cached_context is None:
                        a_next = torch.zeros_like(a_cur)
                    else:
                        model_output = self.pre_model.decode_cached_context(
                            a_cur, beta, decode_context, cached_context,
                            time_emb=feature_time_emb,
                            pred_acc_dest=current_goal_force,
                        )
                        a_next = model_output[0] if isinstance(model_output, tuple) else model_output
                elif target_policy:
                    refresh_mask = refresh_controller.target_refresh_mask(
                        t, p_cur, v_cur, a_cur, new_peds_flag[..., t, :] > 0,
                        near_ped_idx, neigh_ped_mask
                    )
                    if cached_a_next is None:
                        refresh_mask = torch.isfinite(p_cur).all(dim=-1)
                    refresh_now = bool(refresh_mask.any().item())
                    if refresh_now:
                        if p_cur.shape[0] != 1:
                            refresh_mask = torch.isfinite(p_cur).all(dim=-1)
                            model_output = self.pre_model(
                                x=a_cur, beta=beta,
                                context=(curr.detach(), neigh_ped_mask.detach(),
                                         self_feature.detach(), near_ped_idx.detach(),
                                         history_features.detach(), obstacles.detach(),
                                         near_obstacle_idx.detach(), neigh_obs_mask.detach()),
                                nei_list=None, t=None
                            )
                            a_next = model_output[0] if isinstance(model_output, tuple) else model_output
                            source_count = int(refresh_mask.shape[-1])
                            edge_count = int(near_ped_idx.shape[-1] * source_count)
                        else:
                            (ped_features, obs_features, dest_features, near_ped_idx,
                             neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, _) = _refresh_target_geometry(
                                ped, p_cur, v_cur, a_cur, dest_cur, obstacles, refresh_mask,
                                ped_features, obs_features, dest_features, near_ped_idx,
                                neigh_ped_mask, near_obstacle_idx, neigh_obs_mask, args
                            )
                            model_output, source_count, edge_count = run_local_model(
                                self.pre_model, a_cur, beta,
                                (curr.detach(), neigh_ped_mask.detach(),
                                 self_feature.detach(), near_ped_idx.detach(),
                                 history_features.detach(), obstacles.detach(),
                                 near_obstacle_idx.detach(), neigh_obs_mask.detach()),
                                refresh_mask, getattr(args, "egnn_layers", 2)
                            )
                            a_next = model_output
                        if cached_a_next is None:
                            cached_a_next = torch.zeros_like(a_next)
                        cached_a_next = torch.where(
                            refresh_mask.unsqueeze(-1), a_next.detach(), cached_a_next
                        )
                        a_next = cached_a_next
                        refresh_controller.record_refresh(
                            t, p_cur, v_cur, a_cur, refresh_mask, source_count, edge_count
                        )
                    else:
                        a_next = cached_a_next
                else:
                    refresh_now = refresh_controller.should_refresh(
                        t, p_cur, v_cur, a_cur
                    )
                    if refresh_now or cached_a_next is None:
                        model_output = self.pre_model(x=a_cur,  # c, n, 2
                            beta=beta,
                            context=(curr.detach(),
                                     neigh_ped_mask.detach(),
                                     self_feature.detach(),
                                     near_ped_idx.detach(),
                                     history_features.detach(),
                                     obstacles.detach(),
                                     near_obstacle_idx.detach(),
                                     neigh_obs_mask.detach()),
                            nei_list=None,
                            t=None)
                        a_next = model_output[0] if isinstance(model_output, tuple) else model_output
                        cached_a_next = a_next.detach()
                        refresh_controller.record_refresh(t, p_cur, v_cur, a_cur)
                    else:
                        a_next = cached_a_next

                # print(a_next.sum())
                # if a_next[mask_p_[t]].max()>15 or a_next[mask_p_[t]].isnan().any():
                #     pdb.set_trace()
                # dest force part
                self_feature = self_feature
                desired_speed = self_feature[..., -1].unsqueeze(-1)
                temp = torch.norm(self_feature[..., :2], p=2, dim=-1, keepdim=True)
                temp_ = temp.clone()
                temp_[temp_ == 0] = temp_[temp_ == 0] + 0.1  # to avoid zero division
                dest_direction = self_feature[..., :2] / temp_  # des,direction
                pred_acc_dest = (desired_speed * dest_direction - self_feature[..., 2:4]) / self.tau
                pred_acc_ped = a_next - pred_acc_dest
                if t < data.num_frames - 1:
                    dest_force_res[..., t + 1, :, :] = pred_acc_dest
                    ped_force_res[..., t + 1, :, :] = pred_acc_ped

                v_next = v_cur + a_cur * data.time_unit
                p_next = p_cur + v_cur * data.time_unit  # *c, n, 2
            elif self.config.esti_goal == 'pos':
                raise NotImplementedError
                # if self.config.history_dim==6:
                #     p_next = self.diffusion.sample(history_features.unsqueeze(0), dest_features.unsqueeze(0))
                # elif self.config.history_dim==2:
                #     p_next = self.diffusion.sample(history_features[...,:2].unsqueeze(0), dest_features.unsqueeze(0))
                #     v_next = v_cur
                #     a_next = a_cur

            # update destination & mask_p
            out_of_bound = torch.tensor(float('nan'), device=args.device)
            dis_to_dest = torch.norm(p_cur - dest_cur, p=2, dim=-1)
            dest_idx_cur[dis_to_dest < 0.5] += 1  # *c, n
            # TODO: currently don't delete?
            p_next[dest_idx_cur > dest_num - 1, :] = out_of_bound  # destination arrived

            dest_idx_cur[dest_idx_cur > dest_num - 1] -= 1
            dest_idx_cur_ = dest_idx_cur.unsqueeze(-2).unsqueeze(-1)  # *c, 1, n, 1
            dest_idx_cur_ = dest_idx_cur_.repeat(*([1] * (dest_idx_cur_.dim() - 1) + [2]))
            dest_cur = torch.gather(waypoints, -3, dest_idx_cur_).squeeze(1)  # *c, n, 2

            # update everyone's state
            p_cur = p_next  # *c, n, 2
            v_cur = v_next
            a_cur = a_next
            # curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)
            # update hist_v
            hist_v = self_feature[..., :, 2:-3]  # *c, n, 2*x
            hist_v[..., :, :-2] = hist_v[..., :, 2:]
            hist_v[..., :, -2:] = v_cur

            # add newly joined pedestrians
            if t < data.num_frames - 1:
                new_idx = observation[..., t + 1, :]  # c, n
                if torch.sum(new_idx) > 0:
                    p_cur[new_idx == 1] = data.position[..., t + 1, :, :][new_idx == 1, :]
                    v_cur[new_idx == 1] = data.velocity[..., t + 1, :, :][new_idx == 1, :]
                    a_cur[new_idx == 1] = data.acceleration[..., t + 1, :, :][new_idx == 1, :]
                    dest_cur[new_idx == 1] = data.destination[..., t + 1, :, :][new_idx == 1, :]
                    dest_idx_cur[new_idx == 1] = data.dest_idx[..., t + 1, :][new_idx == 1]

                    # update hist_v
                    hist_v[new_idx == 1] = data.self_features[..., t + 1, :, 2:-3][new_idx == 1]

            curr = torch.cat((p_cur, v_cur, a_cur), dim=-1)  # *c, N, 6

            # update hist_features
            if self.config.esti_goal == 'acce':
                history_features[..., :-1, :] = history_features[..., 1:, :].clone()  # history_features: n, len, 6
                history_features[..., -1, :2] = p_cur.clone()
                history_features[..., -1, 2:4] = v_cur.clone()
                history_features[..., -1, 4:6] = a_cur.clone()
                history_features = clear_nan(history_features)

            elif self.config.esti_goal == 'pos':
                if self.config.history_dim == 2:
                    history_features[..., :-1, :] = history_features[:, 1:, :].clone()  # history_features: n, len, 6
                    history_features[..., -1, :2] = p_cur.clone()

            # Rebuild geometry only when the neural model refreshes. Between
            # refreshes the cached model output does not consume these tensors.
            if self.config.esti_goal == 'acce':
                if refresh_now and not target_policy:
                    ped_features, obs_features, dest_features, \
                        near_ped_idx, neigh_ped_mask, near_obstacle_idx, neigh_obs_mask = ped.get_relative_features(
                        p_cur.unsqueeze(-3), v_cur.unsqueeze(-3), a_cur.unsqueeze(-3),
                        dest_cur.unsqueeze(-3), obstacles, args.topk_ped, args.sight_angle_ped,
                        args.dist_threshold_ped, args.topk_obs,
                        args.sight_angle_obs, args.dist_threshold_obs)
                    ped_features = ped_features.squeeze(1)
                    obs_features = obs_features.squeeze(1)
                    dest_features = dest_features.squeeze(1)
                    near_ped_idx = near_ped_idx.squeeze(1)
                    neigh_ped_mask = neigh_ped_mask.squeeze(1)
                    near_obstacle_idx = near_obstacle_idx.squeeze(1)
                    neigh_obs_mask = neigh_obs_mask.squeeze(1)
                else:
                    dest_features = dest_cur - p_cur
                    dest_features[dest_features.isnan()] = 0.

                self_feature = torch.cat((dest_features, hist_v, a_cur, desired_speed), dim=-1)
            elif self.config.esti_goal == 'pos':
                raise NotImplementedError
                dest_features = dest_cur - p_cur
                dest_features[dest_features.isnan()] = 0.

        output = RawData(p_res.squeeze(0), v_res.squeeze(0), a_res.squeeze(0), destination.squeeze(0), destination.squeeze(0), obstacles.squeeze(0),
                              mask_p_new.squeeze(0), meta_data=data.meta_data)
        self.last_refresh_stats = refresh_controller.summary()
        return output, dest_force_res, ped_force_res


