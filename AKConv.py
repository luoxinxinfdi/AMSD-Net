#导入核心架包库
import torch
import torch.nn as nn
import math
from einops import rearrange

class AKConv(nn.Module):
    #输入，输出，参数,布置，偏置参数
    def __init__(self, inc, outc, num_param, stride=1, bias=None):
        super(AKConv, self).__init__()
        #属性设置，保留输入的参数值
        self.num_param = num_param
        self.stride = stride
        #卷积序列
        self.conv = nn.Sequential(nn.Conv2d(inc, outc, kernel_size=(num_param, 1), stride=(num_param, 1), bias=bias),nn.BatchNorm2d(outc),nn.SiLU())  
        #参数卷积层,另外的一个二维卷积(输入通道为inc，输出通道为2 * num_param,卷积核为3，填充为1)
        self.p_conv = nn.Conv2d(inc, 2 * num_param, kernel_size=3, padding=1, stride=stride)
        #将p_conv的初始权重为0
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_full_backward_hook(self._set_lr)

    #定义反向传播钩子
    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = (grad_input[i] * 0.1 for i in range(len(grad_input)))
        grad_output = (grad_output[i] * 0.1 for i in range(len(grad_output)))
 
    def forward(self, x):
        # N is num_param.
        offset = self.p_conv(x)#预测偏移量，offset来接收
        dtype = offset.data.type()#偏移量的暑假类型
        N = offset.size(1) // 2 #在x,y方向偏移的数量
        # (b, 2N, h, w)
        p = self._get_p(offset, dtype)#获取采样点的坐标
        # (b, h, w, 2N)
        p = p.contiguous().permute(0, 2, 3, 1)#确保内存连续
        q_lt = p.detach().floor()#左上角坐标
        q_rb = q_lt + 1#右小角坐标
        #torch.clamp对q_lt和q_rb进行裁剪，确保坐标在图像范围内,并转换成long类型
        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, x.size(2) - 1), torch.clamp(q_lt[..., N:], 0, x.size(3) - 1)],
                         dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, x.size(2) - 1), torch.clamp(q_rb[..., N:], 0, x.size(3) - 1)],
                         dim=-1).long()
        #计算左下角和右上角的坐标
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)
        # clip p,对p进行裁剪，确保采样点坐标在图像范围内
        p = torch.cat([torch.clamp(p[..., :N], 0, x.size(2) - 1), torch.clamp(p[..., N:], 0, x.size(3) - 1)], dim=-1)
        # bilinear kernel (b, h, w, N) 计算双线性插值的权重g_lt、g_rb、g_lb和g_rt
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))
        #_get_x_q方法根据坐标q_lt、q_rb、q_lb和q_rt从输入x中获取相应的值
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        # bilinear #四个方向的线性组合,最后进行特征图的组合添加，得到综合特征图
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt
        #代用_reshape_x_offset方法，对x_offset进行重塑。确保x_offset具有正确的形状以供后续卷积操作使用。
        x_offset = self._reshape_x_offset(x_offset, self.num_param)
        #代码通过一个卷积层self.conv处理重塑后的特征图x_offset
        out = self.conv(x_offset)
 
        return out

    def _get_p_n(self, N, dtype):
        #计算基础整数，用于网格的维度
        base_int = round(math.sqrt(self.num_param))
        #计算网格的行数，每个网格的宽度
        row_number = self.num_param // base_int
        #余数，其他不能完整形成网格的剩余参数数量
        mod_number = self.num_param % base_int
        #创建网格坐标
        p_n_x,p_n_y = torch.meshgrid(
            torch.arange(0, row_number), #x坐标
            torch.arange(0,base_int)) #y坐标
        #将网格坐标铺成一维向量
        p_n_x = torch.flatten(p_n_x)
        p_n_y = torch.flatten(p_n_y)
        #对于不能形成网格的剩余参数，单独处理
        if mod_number >  0:
            mod_p_n_x,mod_p_n_y = torch.meshgrid(
                torch.arange(row_number,row_number+1), #x坐标
                torch.arange(0,mod_number))  #y轴坐标
            #将这些额外的网格坐标铺平
            mod_p_n_x = torch.flatten(mod_p_n_x)
            mod_p_n_y = torch.flatten(mod_p_n_y)
            #将额外的坐标连接到原来的网格坐标上
            p_n_x,p_n_y  = torch.cat((p_n_x,mod_p_n_x)),torch.cat((p_n_y,mod_p_n_y))
        p_n = torch.cat([p_n_x,p_n_y], 0) #将x和y坐标连接起来，形成最终的网格坐标
        p_n = p_n.view(1, 2 * N, 1, 1).type(dtype) #将网格坐标重塑为四维张量，并转换为指定的数据类型
        return p_n  #返回网格坐标
 

    def _get_p_0(self, h, w, N, dtype):
        #使用torch.meshgrid生成一个网格坐标，网格大小为h * w，步长为self.stride
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(0, h * self.stride, self.stride),# x轴坐标，从0开始，步长为self.stride，直到h*self.stride
            torch.arange(0, w * self.stride, self.stride)) #y轴坐标,同理
        # 将生成的网格坐标展平成一维向量，并重塑为四维张量，形状为(1, 1, h, w)
        # 将四维张量在第二个维度上重复N次，以匹配需要的数量
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        # 将x和y坐标张量在第二个维度上连接起来，形成最终的网格坐标张量
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)
        # 将网格坐标张量的数据类型转换为指定的dtype
        # 返回生成的网格坐标张量
        return p_0
 
    def _get_p(self, offset, dtype):
        # 从offset张量中提取出N, h, w的值
        # N是偏移量的一半，因为偏移量张量包含x和y的偏移
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        # 调用_get_p_n方法获取网格坐标偏移量，形状为(1, 2N, 1, 1)
        # (1, 2N, 1, 1)
        # 调用_get_p_0方法获取初始网格坐标，形状为(1, 2N, h, w)
        p_n = self._get_p_n(N, dtype)
        # (1, 2N, h, w)
        # 计算最终的偏移坐标，通过将初始网格坐标p_0、网格坐标偏移量p_n和传入的偏移量offset相加
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p
 
    def _get_x_q(self, x, q, N):
        # 获取q张量的维度信息，b是批量大小，h和w是高度和宽度，_是未使用的维度
        b, h, w, _ = q.size()
        # 获取输入特征图x的宽度，假设在宽度方向上已经进行了填充
        padded_w = x.size(3)
        # 获取输入特征图的通道数c
        c = x.size(1)
        # (b, c, h*w)
        # 将输入特征图x重塑为一个三维张量，形状为(b, c, h*w)，这样每个像素点都在最后一个维度上
        x = x.contiguous().view(b, c, -1)

        # (b, h, w, N)
        # 计算索引，使用偏移量q中的x和y分量，通过(offset_x * padded_w + offset_y)计算每个位置的索引
        index = q[..., :N] * padded_w + q[..., N:]  # offset_x*w + offset_y
        # (b, c, h*w*N)
        # 将索引张量扩展到形状为(b, c, h*w*N)，这样每个通道都有一个索引列表
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        # 使用gather操作根据计算出的索引从x中采样值，得到形状为(b, c, h*w*N)的张量
        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        #返回最后的形状
        return x_offset
 
    @staticmethod
    def _reshape_x_offset(x_offset, num_param):
        b, c, h, w, n = x_offset.size()
        x_offset = rearrange(x_offset, 'b c h w n -> b c (h n) w')
        return x_offset
