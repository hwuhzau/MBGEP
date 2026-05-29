"""
MBGEP模型（高效版）- 交换模块顺序大幅减少计算量
改动：Multi-Branch CNN 放在前面（先降采样），Input Processing Block 放在后面（在短序列上操作）
计算量减少约16倍
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==================== 相对位置偏置 ====================

class RelativePositionBias1D(nn.Module):
    """相对位置偏置1D"""
    def __init__(self, num_positions, channels):
        super(RelativePositionBias1D, self).__init__()
        self.rpb_table = nn.Parameter(torch.zeros(1, channels, num_positions))
        nn.init.trunc_normal_(self.rpb_table, std=0.02)

    def forward(self, x):
        if x.shape[-1] <= self.rpb_table.shape[-1]:
            return x + self.rpb_table[:, :, :x.shape[-1]]
        else:
            rpb = F.interpolate(self.rpb_table, size=x.shape[-1], mode='linear')
            return x + rpb


# ==================== Multi-Branch CNN (放在前面，先降采样) ====================

class BranchCNN(nn.Module):
    """
    单个分支：CNN Layer (kernel=L, stride=L)
    输入是原始通道数，输出是embed_dim
    """
    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.3):
        super().__init__()
        self.kernel_size = kernel_size
        
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, 
                     stride=kernel_size, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
        )
    
    def forward(self, x):
        # Padding到kernel_size的倍数
        seq_len = x.shape[-1]
        pad_len = (self.kernel_size - seq_len % self.kernel_size) % self.kernel_size
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), mode='replicate')
        return self.conv(x)


class MultiBranchCNN(nn.Module):
    """
    多分支CNN：在原始输入上并行降采样
    """
    def __init__(self, in_channels, embed_dim, group_sizes, dropout=0.3):
        super().__init__()
        
        self.branches = nn.ModuleList([
            BranchCNN(in_channels, embed_dim, gs, dropout)
            for gs in group_sizes
        ])
        
        self.group_sizes = group_sizes
    
    def forward(self, x):
        branch_outputs = []
        for branch in self.branches:
            out = branch(x)  # [B, embed_dim, L_i]
            branch_outputs.append(out)
        return branch_outputs


# ==================== Input Processing Block (放在后面，在短序列上操作) ====================

class InputProcessingBlock(nn.Module):
    """
    Input Processing Block: CNN Layer(GELU) → CNN Layer(GELU) → RelativePositionBias
    在降采样后的短序列上操作
    """
    def __init__(self, embed_dim, reduced_len, dropout=0.3):
        super().__init__()
        
        # CNN Layer 1 (GELU)
        self.conv1 = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
        )
        
        # CNN Layer 2 (GELU)
        self.conv2 = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
        )
        
        # Relative Position Bias
        self.rpb = RelativePositionBias1D(reduced_len, embed_dim)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.rpb(x)
        return x


# ==================== Branch Fusion ====================

class BranchFusion(nn.Module):
    """
    Branch Fusion: Two Layer FC → CNN Layer(GELU) → CNN Layer(ReLU)
    """
    def __init__(self, embed_dim, group_sizes, seq_len, vector_dim, dropout=0.3):
        super().__init__()
        
        # 计算每个分支的输出长度
        self.num_groups = [(seq_len + gs - 1) // gs for gs in group_sizes]
        total_groups = sum(self.num_groups)
        
        # Two Layer FC
        fc_input_dim = embed_dim * total_groups
        hidden_dim = max(64, vector_dim * 2)
        
        self.two_layer_fc = nn.Sequential(
            nn.Linear(fc_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            
            nn.Linear(hidden_dim, vector_dim),
            nn.LayerNorm(vector_dim),
            nn.Dropout(dropout * 0.3),
        )
        
        # CNN Layer (GELU)
        self.conv_gelu = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )
        
        # CNN Layer (ReLU)
        self.conv_relu = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
        )
    
    def forward(self, branch_outputs):
        # Concat所有分支 [B, C, sum(L_i)]
        fused = torch.cat(branch_outputs, dim=-1)
        batch_size = fused.shape[0]
        
        # Flatten → Two Layer FC
        fused_flat = fused.reshape(batch_size, -1)
        vector = self.two_layer_fc(fused_flat)  # [B, vector_dim]
        
        # CNN处理
        vector = vector.unsqueeze(1)  # [B, 1, vector_dim]
        vector = self.conv_gelu(vector)
        vector = self.conv_relu(vector)
        vector = vector.squeeze(1)  # [B, vector_dim]
        
        return vector


# ==================== SNP Extractor (高效版) ====================

class LightweightSNPExtractor(nn.Module):
    """
    SNP特征提取器（高效版）：
    Multi-Branch CNN (先降采样) → Input Processing Block (后处理) → Branch Fusion
    """
    def __init__(self, in_channels=4, seq_len=1462, vector_dim=64,
                 group_sizes=[25, 50, 100], embed_dim=16, dropout=0.5):
        super().__init__()
        
        self.seq_len = seq_len
        self.vector_dim = vector_dim
        self.group_sizes = sorted(group_sizes)
        
        # 1. Multi-Branch CNN (先降采样) - 在原始4通道上操作
        self.multi_branch = MultiBranchCNN(in_channels, embed_dim, group_sizes, dropout)
        
        # 计算每个分支输出长度
        self.num_groups = [(seq_len + gs - 1) // gs for gs in group_sizes]
        
        # 2. Input Processing Block (每个分支单独处理)
        self.branch_processors = nn.ModuleList([
            InputProcessingBlock(embed_dim, num_g, dropout)
            for num_g in self.num_groups
        ])
        
        # 3. Branch Fusion
        self.branch_fusion = BranchFusion(
            embed_dim, group_sizes, seq_len, vector_dim, dropout
        )
    
    def forward(self, x, env_vec=None):
        # x: [B, C, L]
        
        # 1. Multi-Branch CNN (先降采样)
        branch_outputs = self.multi_branch(x)
        
        # 2. Input Processing Block (在短序列上处理)
        processed_outputs = []
        for i, (branch_out, processor) in enumerate(zip(branch_outputs, self.branch_processors)):
            processed = processor(branch_out)
            processed_outputs.append(processed)
        
        # 3. Branch Fusion
        vector = self.branch_fusion(processed_outputs)
        
        return vector


# ==================== Environment Encoder ====================

class LightweightEnvironmentEncoder(nn.Module):
    """
    环境编码器：
    Temporal DR: CNN(GELU) → CNN(GELU) → GLU
    Context: CNN × + → CNN → Global Pool
    """
    def __init__(self, env_features, env_timesteps, vector_dim, dropout=0.5):
        super().__init__()
        
        hidden_dim = max(64, env_features * 2)
        
        # Temporal DR: CNN(GELU) → CNN(GELU) → GLU
        self.temporal_dr = nn.Sequential(
            nn.Conv1d(env_features, hidden_dim, kernel_size=5, 
                     stride=2, padding=2, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, 
                     stride=2, padding=2, bias=False),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            
            nn.GLU(dim=1),
        )
        
        # 门控分支
        self.gate_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        
        # 残差后的CNN Layer
        self.post_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
        )
        
        # Global Pool
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 输出映射
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, vector_dim),
            nn.LayerNorm(vector_dim),
            nn.Dropout(dropout * 0.2),
        )
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.temporal_dr(x)
        gate = self.gate_conv(x)
        x = gate * x + x
        x = self.post_conv(x)
        x = self.global_pool(x).squeeze(-1)
        x = self.fc(x)
        return x


# ==================== Cross-Modal Fusion ====================

class CrossModalFusion(nn.Module):
    """跨模态融合"""
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        hidden = max(32, dim // 2)
        
        self.env_gate = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Sigmoid()
        )
        
        self.snp_gate = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Sigmoid()
        )
    
    def forward(self, snp_vec, env_vec):
        snp_weight = self.snp_gate(snp_vec)
        env_weight = self.env_gate(env_vec)
        snp_vec = snp_vec * snp_weight
        env_vec = env_vec * env_weight
        return snp_vec, env_vec


# ==================== 完整MBGEP模型（高效版） ====================

class LightweightGEP_Model(nn.Module):
    """
    MBGEP模型（高效版）
    
    改动：交换SNP分支的模块顺序
    - 原：Input Processing → Multi-Branch
    - 新：Multi-Branch → Input Processing
    
    计算量减少约16倍
    """
    def __init__(self,
                 snp_channels=4,
                 snp_len=5409,
                 env_features=6,
                 env_timesteps=122,
                 vector_dim=64,
                 fusion_dim=128,
                 group_sizes=[100],
                 embed_dim=24,
                 dropout_rate=0.5,
                 use_env_gating=False,
                 use_feature_norm=True,
                 verbose=False):
        super().__init__()
        
        self.use_feature_norm = use_feature_norm
        
        # Environment Encoder
        self.env_embedding = LightweightEnvironmentEncoder(
            env_features=env_features,
            env_timesteps=env_timesteps,
            vector_dim=vector_dim,
            dropout=dropout_rate
        )
        
        if verbose:
            print(f"Group sizes: {group_sizes}")
        
        # SNP Extractor (高效版)
        self.snp_embedding = LightweightSNPExtractor(
            in_channels=snp_channels,
            seq_len=snp_len,
            vector_dim=vector_dim,
            group_sizes=group_sizes,
            embed_dim=embed_dim,
            dropout=dropout_rate
        )
        
        # Cross-Modal Fusion
        self.cross_modal = CrossModalFusion(
            dim=vector_dim,
            dropout=dropout_rate * 0.5
        )
        
        # 预测头
        hidden1 = max(32, fusion_dim)
        hidden2 = max(16, fusion_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(vector_dim * 2, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.6),
            
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.5),
            
            nn.Linear(hidden2, 1)
        )
        
        self._initialize_weights()
        
        if verbose:
            self._print_model_info(snp_len, env_features, env_timesteps, 
                                   vector_dim, group_sizes)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def _print_model_info(self, snp_len, env_features, env_timesteps, vector_dim, group_sizes):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print("=" * 70)
        print("🚀 MBGEP 模型（高效版）- 交换模块顺序")
        print("=" * 70)
        print(f"📊 模型统计:")
        print(f"   - 总参数量: {total_params / 1e6:.4f}M ({total_params:,})")
        print(f"   - 可训练参数: {trainable_params / 1e6:.4f}M")
        print(f"\n⚙️  配置:")
        print(f"   - SNP长度: {snp_len}")
        print(f"   - 环境特征: {env_features} × {env_timesteps}")
        print(f"   - 向量维度: {vector_dim}")
        print(f"   - 分组大小: {group_sizes}")
        print(f"\n💡 优化:")
        print(f"   - Multi-Branch → Input Processing (先降采样)")
        print(f"   - 计算量减少约16倍")
        print("=" * 70)
    
    def forward(self, inputs):
        if isinstance(inputs, tuple):
            if len(inputs) == 2:
                genotype, environment = inputs
            elif len(inputs) == 3:
                genotype, environment, _ = inputs
            else:
                raise ValueError(f"Expected 2 or 3 inputs, got {len(inputs)}")
        else:
            raise ValueError(f"Expected tuple input, got {type(inputs)}")
        
        env_vec = self.env_embedding(environment)
        snp_vec = self.snp_embedding(genotype, None)
        
        if self.use_feature_norm:
            snp_vec = F.normalize(snp_vec, p=2, dim=1)
            env_vec = F.normalize(env_vec, p=2, dim=1)
        
        snp_vec, env_vec = self.cross_modal(snp_vec, env_vec)
        fused = torch.cat([snp_vec, env_vec], dim=1)
        out = self.head(fused).squeeze(-1)
        
        return out


# ==================== 工厂函数 ====================

def create_gep_model(config, device='cuda', use_env_gating=False, verbose=False):
    """创建MBGEP模型（高效版）"""
    
    model = LightweightGEP_Model(
        snp_channels=getattr(config, 'snp_channels', 3),
        snp_len=config.snp_len,
        env_features=config.env_features,
        env_timesteps=config.env_timesteps,
        vector_dim=getattr(config, 'vector_dim', 16),
        fusion_dim=getattr(config, 'fusion_dim', 32),
        group_sizes=getattr(config, 'group_sizes', [25, 50, 100, 200]),
        embed_dim=getattr(config, 'embed_dim', 12),
        dropout_rate=getattr(config, 'dropout_rate', 0.3),
        use_env_gating=use_env_gating,
        use_feature_norm=getattr(config, 'use_feature_norm', True),
        verbose=verbose
    )
    
    model = model.to(device)
    return model


# ==================== 参数量计算工具 ====================

def count_parameters(model):
    """统计模型各部分参数量"""
    total = 0
    details = {}
    
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        details[name] = params
        total += params
    
    return total, details


def estimate_flops(model, snp_len, snp_channels, env_timesteps, env_features, group_sizes, embed_dim):
    """估算FLOPs"""
    flops = {}
    
    # SNP Multi-Branch (先降采样)
    snp_branch_flops = 0
    for gs in group_sizes:
        out_len = (snp_len + gs - 1) // gs
        # Conv: kernel_size * in_ch * out_ch * out_len
        snp_branch_flops += gs * snp_channels * embed_dim * out_len
    flops['snp_multi_branch'] = snp_branch_flops
    
    # SNP Input Processing (在短序列上)
    snp_proc_flops = 0
    for gs in group_sizes:
        out_len = (snp_len + gs - 1) // gs
        # Conv1: 5 * embed * embed * out_len
        snp_proc_flops += 5 * embed_dim * embed_dim * out_len
        # Conv2: 3 * embed * embed * out_len
        snp_proc_flops += 3 * embed_dim * embed_dim * out_len
    flops['snp_input_processing'] = snp_proc_flops
    
    # Environment
    hidden = max(64, env_features * 2)
    reduced_len = env_timesteps // 4
    env_flops = (
        5 * env_features * hidden * (env_timesteps // 2) +  # Conv1
        5 * hidden * hidden * 2 * reduced_len +              # Conv2
        3 * hidden * hidden * reduced_len * 2                # Gate + Post
    )
    flops['environment'] = env_flops
    
    flops['total'] = sum(flops.values())
    return flops


# ==================== 测试 ====================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("参数量和计算量对比分析")
    print("="*70)
    
    # 配置
    snp_len = 16217
    snp_channels = 3
    env_timesteps = 151
    env_features = 7
    group_sizes = [100, 500, 1000]
    embed_dim = 16
    vector_dim = 32
    
    print(f"\n📋 配置:")
    print(f"   SNP: {snp_channels} × {snp_len}")
    print(f"   ENV: {env_features} × {env_timesteps}")
    print(f"   Group sizes: {group_sizes}")
    print(f"   Embed dim: {embed_dim}")
    
    # 估算原版FLOPs
    print(f"\n📊 原版（Input Processing → Multi-Branch）FLOPs估算:")
    orig_input_proc = (7 * snp_channels * embed_dim * snp_len + 
                       5 * embed_dim * embed_dim * snp_len)
    orig_branch = sum(gs * embed_dim * embed_dim * ((snp_len + gs - 1) // gs) 
                      for gs in group_sizes)
    print(f"   Input Processing: {orig_input_proc / 1e6:.2f}M")
    print(f"   Multi-Branch: {orig_branch / 1e6:.2f}M")
    print(f"   总计: {(orig_input_proc + orig_branch) / 1e6:.2f}M")
    
    # 估算新版FLOPs
    print(f"\n📊 新版（Multi-Branch → Input Processing）FLOPs估算:")
    new_branch = sum(gs * snp_channels * embed_dim * ((snp_len + gs - 1) // gs) 
                     for gs in group_sizes)
    new_input_proc = sum((5 + 3) * embed_dim * embed_dim * ((snp_len + gs - 1) // gs) 
                         for gs in group_sizes)
    print(f"   Multi-Branch: {new_branch / 1e6:.2f}M")
    print(f"   Input Processing: {new_input_proc / 1e6:.2f}M")
    print(f"   总计: {(new_branch + new_input_proc) / 1e6:.2f}M")
    
    # 加速比
    speedup = (orig_input_proc + orig_branch) / (new_branch + new_input_proc)
    print(f"\n🚀 加速比: {speedup:.1f}x")
    
    print("\n" + "="*70)