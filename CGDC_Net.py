import torch
import torch.nn as nn
import torch.nn.functional as F


class CGCA(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16):
        super(CGCA, self).__init__()
        self.num_channels = num_channels
        self.reduction_ratio = reduction_ratio
        
        # Shared MLP using Linear layers
        self.shared_MLP = nn.Sequential(
            nn.Linear(num_channels, num_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(num_channels // reduction_ratio, num_channels)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def get_scales(self, size):
        """生成从1到size的所有奇数尺度"""
        scales = []
        for i in range(1, size + 1, 2):  # 从1开始，步长为2，只取奇数
            scales.append(i)
        return scales
    
    def multi_scale_pooling(self, x, scales):
        """对不同尺度进行平均池化，返回(B, L, C)格式"""
        B, C, H, W = x.size()
        pooled_features = []
        
        for scale in scales:
            if scale == min(H, W):  # 全局池化
                pooled = F.adaptive_avg_pool2d(x, (1, 1))  # (B, C, 1, 1)
            else:
                # 计算围绕中心的scale x scale区域
                center_h, center_w = H // 2, W // 2
                half_scale = scale // 2
                
                # 确保不超出边界
                start_h = max(0, center_h - half_scale)
                end_h = min(H, center_h + half_scale + 1)
                start_w = max(0, center_w - half_scale)
                end_w = min(W, center_w + half_scale + 1)
                
                # 提取中心区域并进行平均池化
                center_region = x[:, :, start_h:end_h, start_w:end_w]
                pooled = F.adaptive_avg_pool2d(center_region, (1, 1))  # (B, C, 1, 1)
            
            # 将(B, C, 1, 1)压缩为(B, C)
            pooled = pooled.squeeze(-1).squeeze(-1)  # (B, C)
            pooled_features.append(pooled)
        
        # 堆叠所有尺度的特征: (B, L, C)
        stacked_features = torch.stack(pooled_features, dim=1)  # (B, L, C)
        
        return stacked_features
    
    def forward(self, x):
        B, C, H, W = x.size()
        
        # 获取所有奇数尺度
        max_size = min(H, W)
        scales = self.get_scales(max_size)
        
        # 多尺度池化得到(B, L, C)
        multi_scale_features = self.multi_scale_pooling(x, scales)  # (B, L, C)
        

        
        # 通过shared MLP
        mlp_output = self.shared_MLP(multi_scale_features)  # (B*L, C)
        
        
        # 对多个尺度的attention进行聚合(这里使用平均)
        # 也可以使用其他聚合方式，比如最大值、加权平均等
        attention_weights = torch.mean(mlp_output, dim=1)  # (B, C)
        
        # 应用sigmoid激活
        attention_weights = self.sigmoid(attention_weights)  # (B, C)
        
        # 重塑为(B, C, 1, 1)以便与原始特征图相乘
        attention_map = attention_weights.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        
        return attention_map*x



class CGSA(nn.Module):
    """
    基于中心像素的Top-K空间注意力
    1. 从中心像素得到前k个最大的特征所在的通道索引
    2. 提取这k个通道的完整特征图
    3. 用conv将k个特征图变成1个通道
    4. 用sigmoid得到注意力图
    """
    def __init__(self, n,  kernel_size=1,k=10):
        super(CGSA, self).__init__()
        

        self.k = k
        
        # 核心：用conv将k个通道变成1个通道
        self.conv = nn.Conv2d(k, 1, kernel_size=kernel_size,padding=kernel_size//2) #
        
    def forward(self, x):
        batch_size, channels, height, width = x.size()
        
        # 1. 提取中心像素的特征向量
        center_features = x[:, :, height//2, width//2]  # (batch_size, channels)
        
        # 2. 找到中心像素前k个最大的特征所在的通道索引
        _, topk_indices = torch.topk(center_features, self.k, dim=1)  # (batch_size, k)
        
        # 3. 提取这k个通道的完整特征图
        # topk_feature_maps = []
        # for b in range(batch_size):
        #     batch_maps = []
        #     for i in range(self.k):
        #         channel_idx = topk_indices[b, i].item()
        #         # 提取整个通道的特征图
        #         channel_map = x[b, channel_idx, :, :]  # (height, width)
        #         batch_maps.append(channel_map)
        #     batch_maps = torch.stack(batch_maps, dim=0)  # (k, height, width)
        #     topk_feature_maps.append(batch_maps)
        
        # topk_feature_maps = torch.stack(topk_feature_maps, dim=0)  # (batch_size, k, height, width)
        topk_indices = topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x.size(2), x.size(3))  # (B, k, H, W)

# 使用 gather 提取 top-k 特征图
        topk_feature_maps = torch.gather(x, 1, topk_indices)  
        
        # 4. 用conv将k个通道变成1个通道
        attention_logits = self.conv(topk_feature_maps)  # (batch_size, 1, height, width)
        
        # 5. 用sigmoid得到注意力图
        attention_map = torch.sigmoid(attention_logits)
        
        # 6. 应用注意力
        attended_features = x * attention_map
        
        return attended_features

class CGCBA(nn.Module):
    def __init__(self, num_channels,n, reduction_ratio=16, kernel_size=3):
        super(CGCBA, self).__init__()
        self.ca = CGCA(num_channels, reduction_ratio)
        self.sa = CGSA(n,kernel_size)

    def forward(self, x):
        x = self.ca(x)

        x = self.sa(x)  
        return x



class CDConv(nn.Conv2d):
    """ 
    动态卷积 - 基于多尺度中心区域生成空间调制因子
    使用低秩分解方式生成调制系数：一个卷积同时生成cout、cin和k*k的调制因子
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, 
                 padding=1, dilation=1, groups=1, bias=True, 
                 use_modulation=True):
        super(CDConv, self).__init__(
            in_channels, out_channels, kernel_size, stride, 
            padding, dilation, groups, bias
        )
        
        self.use_modulation = use_modulation
        k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        
        # 只在启用调制时创建调制网络
        if self.use_modulation:
            # 一个卷积同时生成三部分调制因子
            # 输入: [B, cin, 1, 1]
            # 输出: [B, cout+cin+k*k, 1, 1]
            self.modulation_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels + in_channels + k * k, 
                         kernel_size=1, bias=True),
                nn.Sigmoid()
            )
        else:
            self.modulation_conv = None
    
    def get_scales(self, size):
        """生成从1到size的所有奇数尺度"""
        scales = []
        for i in range(1, size + 1, 2):  # 从1开始，步长为2，只取奇数
            scales.append(i)
        return scales
    
    def multi_scale_pooling(self, x, scales):
        """对不同尺度进行平均池化，返回(B, L, C, 1, 1)格式"""
        B, C, H, W = x.size()
        pooled_features = []
        
        for scale in scales:
            if scale == min(H, W):  # 全局池化
                pooled = F.adaptive_avg_pool2d(x, (1, 1))  # (B, C, 1, 1)
            else:
                # 计算围绕中心的scale x scale区域
                center_h, center_w = H // 2, W // 2
                half_scale = scale // 2
                
                # 确保不超出边界
                start_h = max(0, center_h - half_scale)
                end_h = min(H, center_h + half_scale + 1)
                start_w = max(0, center_w - half_scale)
                end_w = min(W, center_w + half_scale + 1)
                
                # 提取中心区域并进行平均池化
                center_region = x[:, :, start_h:end_h, start_w:end_w]
                pooled = F.adaptive_avg_pool2d(center_region, (1, 1))  # (B, C, 1, 1)
            
            pooled_features.append(pooled)
        
        # 堆叠所有尺度的特征: (B, L, C, 1, 1)
        stacked_features = torch.stack(pooled_features, dim=1)  # (B, L, C, 1, 1)
        
        return stacked_features
    
    def forward(self, x):
        # 如果不使用调制，直接使用标准卷积
        if not self.use_modulation:
            return super(CDConv, self).forward(x)
        
        # 使用动态调制的卷积
        B, C, H, W = x.shape
        k = self.kernel_size[0] if isinstance(self.kernel_size, tuple) else self.kernel_size
        
        # 获取所有奇数尺度
        max_size = min(H, W)
        scales = self.get_scales(max_size)
        
        # 多尺度池化得到(B, L, C, 1, 1)
        multi_scale_features = self.multi_scale_pooling(x, scales)  # (B, L, C, 1, 1)
        L = len(scales)
        
        # 重塑为(B*L, C, 1, 1)以便通过modulation_conv
        multi_scale_features = multi_scale_features.view(B * L, C, 1, 1)
        
        # === 一次卷积生成所有调制因子 ===
        # [B*L, cout+cin+k*k, 1, 1]
        mod_all = self.modulation_conv(multi_scale_features)
        
        # 重塑为(B, L, cout+cin+k*k, 1, 1)并平均聚合
        mod_all = mod_all.view(B, L, self.out_channels + self.in_channels + k * k, 1, 1)
        mod_all = torch.mean(mod_all, dim=1)  # [B, cout+cin+k*k, 1, 1]
        mod_all = mod_all.squeeze(-1).squeeze(-1)  # [B, cout+cin+k*k]
        
        # === 分离三部分调制因子 ===
        mod_cout = mod_all[:, :self.out_channels]  # [B, cout]
        mod_cin = mod_all[:, self.out_channels:self.out_channels + self.in_channels]  # [B, cin]
        mod_spatial = mod_all[:, self.out_channels + self.in_channels:]  # [B, k*k]
        
        # 重塑空间调制因子
        mod_spatial = mod_spatial.view(B, k, k)  # [B, k, k]
        
        # === 通过三次外积得到完整调制矩阵 ===
        # 重塑为便于广播的形状
        mod_cout = mod_cout.view(B, self.out_channels, 1, 1, 1)  # [B, cout, 1, 1, 1]
        mod_cin = mod_cin.view(B, 1, self.in_channels, 1, 1)  # [B, 1, cin, 1, 1]
        mod_spatial = mod_spatial.view(B, 1, 1, k, k)  # [B, 1, 1, k, k]
        
        # 三次外积（广播乘法）得到 [B, cout, cin, k, k]
        spatial_mod = mod_cout * mod_cin * mod_spatial  # [B, cout, cin, k, k]
        
        # 对原始权重进行空间调制
        w_base = self.weight.unsqueeze(0)  # [1, cout, cin, k, k]
        w_modulated = w_base * spatial_mod  # [B, cout, cin, k, k]
        
        # 动态卷积
        x_grouped = x.view(1, B * self.in_channels, H, W)
        w_grouped = w_modulated.view(B * self.out_channels, self.in_channels, k, k)
        out = F.conv2d(x_grouped, w_grouped, None, self.stride, 
                      self.padding, self.dilation, B)
        out = out.view(B, self.out_channels, out.size(2), out.size(3))
        
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)
        
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, conv='dy',kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        if conv=='dy':
            self.conv = CDConv(in_channels, out_channels, kernel_size)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, n,reduction_ratio=16, kernel_size=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvBlock(in_channels, out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels)
        self.cbam = CGCBA(out_channels,n, reduction_ratio, kernel_size)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.cbam(x)
        x = x + residual
        return x

class CGDC_Net(nn.Module):
    def __init__(self, inputdim, n, num_classes=10, num_residual_blocks=2,dim=128):
        super(CGDC_Net, self).__init__()
        self.conv1 = ConvBlock(inputdim, dim)
        self.blocks = nn.ModuleList([ResidualBlock(dim, dim,n) for _ in range(num_residual_blocks)])
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        for block in self.blocks:
            x = block(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x