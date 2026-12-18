import torch
import torch.nn as nn
import torch.nn.functional as F


# 基础神经网络层 MLP：实现向量提纯、降噪
class MLP(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(MLP, self).__init__()
        self.merge_layer = nn.Linear(input_dim, latent_dim, bias=True)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.fc = nn.Linear(latent_dim, latent_dim, bias=True)

    def forward(self, x):
        x = self.merge_layer(x)
        x = self.act(x)
        x = self.fc(x)
        return x


# 从相似会话中提取上下文表示 rc
# 四大元件之一：query-aware context attention + gate
# 作用：把“相似会话平均池化”改成“与当前 session 更匹配的相似会话获得更高权重”
class DeterministicNet(nn.Module):
    def __init__(self, input_dim, latent_dim, y_dim, use_attention=False):
        super().__init__()
        self.num_classes = y_dim
        self.use_attention = use_attention

        self.mlp = MLP(input_dim + y_dim, latent_dim)

        self.attn_mlp = nn.Sequential(
            nn.Linear(latent_dim * 4, latent_dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Linear(latent_dim, 1)
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Linear(latent_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, sample, label, query=None):
        """
        sample: [C, D] 相似会话向量
        label:  [C, D] 相似会话 target/label embedding
        query:  [1, D] 当前目标会话向量，可选

        return: [1, D]
        """
        enc_input = torch.cat([sample, label], dim=-1)
        enc_output = self.mlp(enc_input)  # [C, D]

        # 不开启 attention，完全退回原始 mean pooling
        if (not self.use_attention) or (query is None):
            hidden = enc_output.mean(dim=0, keepdim=True)
            return hidden

        if query.dim() == 1:
            query = query.unsqueeze(0)

        q = query.expand(enc_output.size(0), -1)

        attn_input = torch.cat([
            enc_output,
            q,
            enc_output * q,
            torch.abs(enc_output - q)
        ], dim=-1)

        attn_score = self.attn_mlp(attn_input).squeeze(-1)
        attn_weight = torch.softmax(attn_score, dim=0).unsqueeze(-1)

        gate_input = torch.cat([
            enc_output,
            q,
            enc_output * q
        ], dim=-1)

        gate = self.gate_mlp(gate_input)

        weight = attn_weight * gate
        weight = weight / (weight.sum(dim=0, keepdim=True) + 1e-8)

        hidden = torch.sum(weight * enc_output, dim=0, keepdim=True)
        return hidden


# 概率编码器：生成用户兴趣的高斯分布
class LatentNet(nn.Module):
    def __init__(self, input_dim, latent_dim, num_latent):
        super().__init__()
        self.mlp = MLP(input_dim * 2, latent_dim)
        self.mean_layer = MLP(latent_dim, latent_dim)
        self.log_var_layer = MLP(latent_dim, latent_dim)
        self.num_latent = num_latent

    def forward(self, sample, y):
        enc_input = torch.cat([sample, y], dim=-1)
        enc_output = self.mlp(enc_input)

        hidden = enc_output.mean(dim=0, keepdim=True)

        mean = self.mean_layer(hidden)
        log_var = self.log_var_layer(hidden)
        sigma = 0.1 + 0.9 * F.softplus(log_var)

        z = []
        for _ in range(self.num_latent):
            z.append(self.sample(mean, sigma))

        z = torch.stack(z, dim=1)  # [1, T, D]
        return mean, sigma, z

    def sample(self, mean, std):
        eps = torch.randn_like(std)
        sample = mean + std * eps
        return sample


# 融合所有信息 → 输出最终推荐特征
class Decoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.mlp = MLP(input_dim, latent_dim)

    def forward(self, x):
        x = self.mlp(x)
        return x
