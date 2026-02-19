import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# 复用你之前的 AKConv 作为带膨胀的自适应卷积基础
class AKConv(nn.Module):
    def __init__(self, inc, outc, num_param, stride=1, bias=None):
        super(AKConv, self).__init__()
        self.num_param = num_param
        self.stride = stride
        self.conv = nn.Sequential(
            nn.Conv2d(inc, outc, kernel_size=(num_param, 1), stride=(num_param, 1), bias=bias),
            nn.BatchNorm2d(outc),
            nn.SiLU()
        )
        self.p_conv = nn.Conv2d(inc, 2 * num_param, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_full_backward_hook(self._set_lr)

    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = tuple(g * 0.1 if g is not None else None for g in grad_input)
        grad_output = tuple(g * 0.1 if g is not None else None for g in grad_output)
        return grad_input, grad_output

    def forward(self, x):
        offset = self.p_conv(x)
        dtype = offset.dtype
        N = offset.size(1) // 2
        p = self._get_p(offset, dtype)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([
            torch.clamp(q_lt[..., :N], 0, x.size(2)-1),
            torch.clamp(q_lt[..., N:], 0, x.size(3)-1)
        ], dim=-1).long()
        q_rb = torch.cat([
            torch.clamp(q_rb[..., :N], 0, x.size(2)-1),
            torch.clamp(q_rb[..., N:], 0, x.size(3)-1)
        ], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        p = torch.cat([
            torch.clamp(p[..., :N], 0, x.size(2)-1),
            torch.clamp(p[..., N:], 0, x.size(3)-1)
        ], dim=-1)

        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        x_offset = (
            g_lt.unsqueeze(1) * x_q_lt +
            g_rb.unsqueeze(1) * x_q_rb +
            g_lb.unsqueeze(1) * x_q_lb +
            g_rt.unsqueeze(1) * x_q_rt
        )
        x_offset = self._reshape_x_offset(x_offset, self.num_param)
        out = self.conv(x_offset)
        return out

    def _get_p_n(self, N, dtype):
        base_int = round(torch.sqrt(torch.tensor(self.num_param)).item())
        row_number = self.num_param // base_int
        mod_number = self.num_param % base_int
        p_n_x, p_n_y = torch.meshgrid(torch.arange(row_number), torch.arange(base_int), indexing='ij')
        p_n_x = torch.flatten(p_n_x)
        p_n_y = torch.flatten(p_n_y)
        if mod_number > 0:
            mod_p_n_x, mod_p_n_y = torch.meshgrid(
                torch.arange(row_number, row_number+1),
                torch.arange(mod_number),
                indexing='ij'
            )
            mod_p_n_x = torch.flatten(mod_p_n_x)
            mod_p_n_y = torch.flatten(mod_p_n_y)
            p_n_x = torch.cat([p_n_x, mod_p_n_x])
            p_n_y = torch.cat([p_n_y, mod_p_n_y])
        p_n = torch.cat([p_n_x, p_n_y], dim=0)
        p_n = p_n.view(1, 2*N, 1, 1).type(dtype)
        return p_n

    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(0, h*self.stride, self.stride),
            torch.arange(0, w*self.stride, self.stride),
            indexing='ij'
        )
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], dim=1).type(dtype)
        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.size(1)//2, offset.size(2), offset.size(3)
        p_n = self._get_p_n(N, dtype)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        index = q[..., :N] * padded_w + q[..., N:]
        index = index.contiguous().unsqueeze(1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        return x_offset

    @staticmethod
    def _reshape_x_offset(x_offset, num_param):
        b, c, h, w, n = x_offset.size()
        x_offset = rearrange(x_offset, 'b c h w n -> b c (h n) w')
        return x_offset

# 带膨胀的自适应卷积 DilateAKConv
class DilateAKConv(nn.Module):
    def __init__(self, inc, outc, num_param, dilation=1, stride=1, bias=None):
        super(DilateAKConv, self).__init__()
        self.akconv = AKConv(inc, outc, num_param, stride, bias)
        self.dilation = dilation

    def forward(self, x):
        if self.dilation > 1:
            x = F.interpolate(x, scale_factor=self.dilation, mode='bilinear', align_corners=False)
        x = self.akconv(x)
        if self.dilation > 1:
            x = F.interpolate(x, scale_factor=1/self.dilation, mode='bilinear', align_corners=False)
        return x

# 深度可分离卷积 DSCConv
class DSCConv(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1):
        super(DSCConv, self).__init__()
        self.dw = nn.Conv2d(inc, inc, kernel_size=kernel_size, padding=padding, stride=stride, groups=inc)
        self.pw = nn.Conv2d(inc, outc, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(outc)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# MSRF 模块
class MSRF(nn.Module):
    def __init__(self, in_channels, num_param=9, dilations=[1,2,3,4]):
        super(MSRF, self).__init__()
        self.in_channels = in_channels
        self.split_channels = in_channels // 4
        self.dilations = dilations

        # 4 个带膨胀的自适应卷积分支
        self.branch_convs = nn.ModuleList([
            DilateAKConv(
                inc=self.split_channels,
                outc=self.split_channels,
                num_param=num_param,
                dilation=d
            ) for d in dilations
        ])

        # Winner 模块：C/4 个 DSCConv，每个融合 4 个分支的对应通道组
        self.winner_convs = nn.ModuleList([
            DSCConv(
                inc=4 * self.split_channels,
                outc=self.split_channels
            ) for _ in range(self.split_channels)
        ])

        # 最终投影 + 残差
        self.final_proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 1. 按通道切分为 4 个分支
        x_split = torch.chunk(x, 4, dim=1)  # 每个分支: [B, C/4, H, W]

        # 2. 每个分支经过带膨胀的自适应卷积
        branch_outs = []
        for i, conv in enumerate(self.branch_convs):
            out = conv(x_split[i])
            branch_outs.append(out)  # 每个分支输出: [B, C/4, H, W]

        # 3. Winner 模块：对每个通道组 j，融合 4 个分支的第 j 组
        # 先把 4 个分支的特征在通道维度拼接: [B, C, H, W]
        fused_groups = []
        for j in range(self.split_channels):
            # 取出每个分支的第 j 个通道组: [B, 1, H, W]
            group_j = [branch_outs[i][:, j:j+1, :, :] for i in range(4)]
            # 拼接成 [B, 4, H, W]
            group_j = torch.cat(group_j, dim=1)
            # 用 DSCConv 融合
            h_j = self.winner_convs[j](group_j)  # [B, C/4, H, W]
            fused_groups.append(h_j)

        # 4. 拼接所有融合组，得到 [B, C, H, W]
        fused = torch.cat(fused_groups, dim=1)

        # 5. 最终投影 + 残差连接
        out = self.final_proj(fused)
        out = out + x  # 残差连接，对应图中 "+" 与 BatchNorm+ReLU

        return out