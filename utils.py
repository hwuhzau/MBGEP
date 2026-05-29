import logging
import numpy as np
from torch.utils.data import Dataset
import torch
import os.path
from torch import nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def bulit_logger(file_path):
    """制作一个Python日志，便于保存实验记录"""
    my_logger = logging.getLogger('my_logger')
    my_logger.setLevel(logging.INFO)
    # 清除已存在的 handlers，避免重复日志
    if my_logger.hasHandlers():
        my_logger.handlers.clear()
    log_format = '%(asctime)s | %(message)s'
    formatter = logging.Formatter(log_format, datefmt='%m/%d %I:%M:%S %p')
    file_handler = logging.FileHandler(file_path)
    file_handler.setFormatter(formatter)
    my_logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    my_logger.addHandler(stream_handler)
    return my_logger


def standardization_mu_sigama(da):
    """计算并输出训练集的均值和标准差"""
    mu = np.mean(da, axis=0)
    sigma = np.std(da, axis=0)
    return mu, sigma


def standardization(da, mu, sigma):
    """
    根据均值和标准差得到标准化数据
    :param da: 数据
    :param mu: 均值
    :param sigma: 标准差
    :return: 标准化后的数据
    """
    return (da - mu) / sigma


class Mydataset_xy(Dataset):
    """
    修改版生成器：输出(batch, 4, 5409)格式的SNP数据
    
    改动说明：
    - 原版输出: (1, 1, snp_len) 单通道
    - 新版输出: (4, snp_len) 四通道，适配融合模型
    """
    def __init__(self, x, y, channels=4):
        """
        Args:
            x: SNP数据 (n_samples, snp_len)
            y: 标签 (n_samples,)
            channels: 输出通道数，默认4
        """
        self.x = x
        self.y = y
        self.channels = channels

    def __getitem__(self, item):
        x = self.x[item]
        y = self.y[item]
        
        y = np.array(y)
        x = np.array(x)
        
        # 🔥 关键修改：转换为(4, snp_len)格式
        # 方法1: 简单复制4份（最直接）
        # x = np.tile(x, (self.channels, 1))  # (channels, snp_len)
        
        # 方法2: 可以添加不同的变换，增加通道多样性（可选）
        # x_variants = []
        # x_variants.append(x)  # 原始
        # x_variants.append(1 - x)  # 反转
        # x_variants.append(x * 0.8)  # 缩放
        # x_variants.append(np.roll(x, shift=1))  # 平移
        # x = np.stack(x_variants, axis=0)  # (4, snp_len)
        
        x = torch.from_numpy(x).type(torch.float)
        y = y.astype(np.float32)
        y = torch.from_numpy(y).type(torch.float)
        
        return x, y

    def __len__(self):
        return len(self.x)


def save_model(state, p_name, is_best=False):
    """
    保存较优模型
    支持保存完整模型对象或state_dict
    """
    if is_best:
        best_filename = os.path.join(f'{p_name}/best_model.pth.tar')
        # 如果传入的是模型对象，保存整个模型
        if isinstance(state, nn.Module):
            torch.save(state, best_filename)
        # 如果传入的是state_dict或其他内容，直接保存
        else:
            torch.save(state, best_filename)


def save_checkpoint(state, p_name, epoch):
    """
    保存checkpoint
    """
    checkpoint_filename = os.path.join(f'{p_name}/checkpoint_epoch_{epoch}.pth')
    torch.save(state, checkpoint_filename)


def init_weights(m):
    """针对不同类型的层使用不同的初始化方法"""
    # 如果是卷积层
    if type(m) == nn.Conv2d:
        # torch.nn.init.normal_(m.weight, mean=0, std=0.5)
        # torch.nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        torch.nn.init.xavier_uniform_(m.weight.data)
        # torch.nn.init.constant_(m.bias, 0.1)
    # 如果是全连接层
    if type(m) == nn.Linear:
        m.weight.data.normal_(0, 0.01)
        # m.bias.data.zero_()
    if type(m) == nn.BatchNorm2d:
        # m.weight.data.fill_(1)
        m.bias.data.zero_()
    # torch.nn.init.kaiming_normal(m.weight, mode="fan_in", nonlinearity="relu")


def get_path(my_path):
    """
    判断是否存在该路径而已
    """
    if not os.path.exists(my_path):
        os.makedirs(my_path)
    return my_path


def log_csv(best_epoch, train, valid, test, config):
    """
    用来自动记录不同训练结果，而不用每次自动手动选择
    :param sota: 预测的具体表型
    :param comfig: 配置参数
    """
    csv_path = os.path.join(config.got_csv, "all.csv")
    if not os.path.exists(csv_path):
        csv_log = pd.DataFrame()
        a1 = []
        a2 = []
        for attr, value in sorted(vars(config).items()):
            a1 += [str(attr)]
            a2 += [str(value)]
        for j, i in enumerate(a2):
            csv_log.loc[0, j] = i
        csv_log.columns = a1
        csv_log.to_csv(csv_path, index=False)
    else:
        csv_log = pd.read_csv(csv_path, dtype=object)
        csv_log = pd.DataFrame(csv_log)
        b = len(csv_log)
        a1 = []
        a2 = []
        for attr, value in sorted(vars(config).items()):
            a1 += [str(attr)]
            a2 += [str(value)]
        csv_log.loc[b, :] = a2
        csv_log.columns = a1
        csv_log.to_csv(csv_path, index=False)


class EarlyStopping:
    """早停类，用于防止过拟合"""
    def __init__(self, patience=15, min_delta=1e-4, mode='max', logger=None):
        """
        Args:
            patience: 容忍多少个epoch没有改善
            min_delta: 最小改善阈值
            mode: 'max' 表示指标越大越好（如Pearson），'min' 表示指标越小越好（如Loss）
            logger: 日志记录器
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.logger = logger
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, epoch, score):
        """
        Args:
            epoch: 当前epoch
            score: 当前评估指标（如validation Pearson或validation loss）
        
        Returns:
            should_stop: 是否应该停止训练
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        # 判断是否改善
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            if self.logger:
                self.logger.info(f'验证指标改善: {score:.5f} (最佳epoch: {epoch+1})')
        else:
            self.counter += 1
            if self.logger:
                self.logger.info(f'验证指标未改善 ({self.counter}/{self.patience}), 当前: {score:.5f}, 最佳: {self.best_score:.5f} (epoch {self.best_epoch+1})')
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.logger:
                    self.logger.info(f'早停触发! 在epoch {epoch+1}停止训练')
                    self.logger.info(f'   最佳epoch: {self.best_epoch+1}, 最佳指标: {self.best_score:.5f}')
                return True
        
        return False
    
    def reset(self):
        """重置早停状态"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
