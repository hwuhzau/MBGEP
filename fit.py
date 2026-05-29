"""
训练和验证函数 - 清理版
移除了：
1. AdaptiveLoss类
2. LabelSmoothingLoss类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error
from torch.cuda.amp import autocast, GradScaler


def calculate_strategy_metrics(y_true, y_pred, predata_type, env_info=None):
    """根据策略计算相应的指标"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 【修复NaN问题】过滤掉NaN和Inf值
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_true) | np.isinf(y_pred))
    
    if valid_mask.sum() < 2:  # 至少需要2个有效样本才能计算相关系数
        return 0.0, float('inf')
    
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]
    
    # 检查是否有足够的方差
    if np.std(y_true_valid) < 1e-8 or np.std(y_pred_valid) < 1e-8:
        return 0.0, mean_absolute_error(y_true_valid, y_pred_valid)

    overall_pearson, _ = pearsonr(y_true_valid, y_pred_valid)
    overall_mae = mean_absolute_error(y_true_valid, y_pred_valid)

    if predata_type == "predata2" and env_info is not None:
        env_pearson_scores = []
        unique_envs = np.unique(env_info[valid_mask])  # 【修复】只使用有效样本的环境信息

        for env in unique_envs:
            env_mask_original = env_info == env
            env_mask_valid = env_mask_original & valid_mask  # 【修复】结合有效性检查
            env_samples = np.sum(env_mask_valid)
            
            if env_samples >= 5:
                env_y_true = y_true[env_mask_valid]
                env_y_pred = y_pred[env_mask_valid]
                
                # 检查环境内是否有足够的方差
                if np.std(env_y_true) > 1e-8 and np.std(env_y_pred) > 1e-8:
                    env_pearson, _ = pearsonr(env_y_true, env_y_pred)
                    # 【修复】检查计算出的pearson是否有效
                    if not (np.isnan(env_pearson) or np.isinf(env_pearson)):
                        env_pearson_scores.append(env_pearson)

        if env_pearson_scores:
            avg_env_pearson = np.mean(env_pearson_scores)
            return avg_env_pearson, overall_mae

    return overall_pearson, overall_mae


def calculate_r2_loss(y_pred, y_true):
    """计算基于R²的损失函数: 1 - R²"""
    y_mean = torch.mean(y_true)
    tss = torch.sum((y_true - y_mean) ** 2)
    rss = torch.sum((y_true - y_pred) ** 2)
    r2 = 1 - (rss / (tss + 1e-8))
    return 1 - r2


def calculate_environment_aware_r2_loss(y_pred, y_true, env_info):
    """计算环境感知的1-R²损失函数（用于策略2）"""
    if env_info is None:
        return calculate_r2_loss(y_pred, y_true)

    unique_envs = torch.unique(env_info)
    env_r2_scores = []
    valid_envs = 0

    for env in unique_envs:
        env_mask = env_info == env
        env_samples = torch.sum(env_mask)

        if env_samples >= 3:
            env_pred = y_pred[env_mask]
            env_true = y_true[env_mask]

            env_mean = torch.mean(env_true)
            env_tss = torch.sum((env_true - env_mean) ** 2)
            env_rss = torch.sum((env_true - env_pred) ** 2)

            if env_tss > 1e-8:
                env_r2 = 1 - (env_rss / env_tss)
                env_r2_scores.append(env_r2)
                valid_envs += 1

    if valid_envs > 0:
        avg_env_r2 = torch.stack(env_r2_scores).mean()
        return 1 - avg_env_r2
    else:
        return calculate_r2_loss(y_pred, y_true)


def fit(epoch, model, trainloader, validloader, device, loss_fn, opti, 
        exp_lr_scheduler, logger, config, ema=None, clip_grad_norm=1.0,
        use_amp=True, scaler=None):
    """
    训练和验证函数 - 清理版
    
    参数:
    - use_amp: 是否使用混合精度训练
    - scaler: GradScaler对象（用于混合精度）
    """
    
    model.train()
    ture_train, pre_train = [], []
    train_env_info = []
    train_running_loss = 0
    
    # 记录时间
    import time
    batch_time_start = time.time()

    for tra_j, batch_data in enumerate(trainloader):
        if len(batch_data[0]) == 3:
            tra_inputs, tra_y = batch_data
            tra_genotype, tra_environment, batch_env_info = tra_inputs
            batch_env_info = batch_env_info.to(device)
        else:
            tra_inputs, tra_y = batch_data
            tra_genotype, tra_environment = tra_inputs
            batch_env_info = None
        
        tra_genotype = tra_genotype.to(device, non_blocking=True)  # 异步传输
        tra_environment = tra_environment.to(device, non_blocking=True)
        tra_y = tra_y.to(device, non_blocking=True)

        opti.zero_grad(set_to_none=True)  # 更高效的梯度清零
        
        # 混合精度前向传播
        if use_amp and scaler is not None:
            with autocast():
                tra_y_pre = model((tra_genotype, tra_environment))
                
                if torch.isnan(tra_y_pre).any():
                    logger.warning(f"⚠️ Epoch {epoch+1}, Batch {tra_j}: NaN detected in predictions!")
                    continue

                # 使用1-R²环境感知损失（策略2）
                if config.predata_type == "predata2" and batch_env_info is not None:
                    tra_loss = calculate_environment_aware_r2_loss(
                        tra_y_pre, tra_y, batch_env_info
                    )
                else:
                    tra_loss = loss_fn(tra_y_pre, tra_y)

            if torch.isnan(tra_loss):
                logger.warning(f"⚠️ Epoch {epoch+1}, Batch {tra_j}: NaN loss!")
                continue

            # 混合精度反向传播
            scaler.scale(tra_loss).backward()
            
            if clip_grad_norm > 0:
                scaler.unscale_(opti)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            
            scaler.step(opti)
            scaler.update()
        else:
            # 常规训练（不使用混合精度）
            tra_y_pre = model((tra_genotype, tra_environment))
            
            if torch.isnan(tra_y_pre).any():
                logger.warning(f"⚠️ Epoch {epoch+1}, Batch {tra_j}: NaN detected in predictions!")
                continue

            if config.predata_type == "predata2" and batch_env_info is not None:
                tra_loss = calculate_environment_aware_r2_loss(
                    tra_y_pre, tra_y, batch_env_info
                )
            else:
                tra_loss = loss_fn(tra_y_pre, tra_y)

            if torch.isnan(tra_loss):
                logger.warning(f"⚠️ Epoch {epoch+1}, Batch {tra_j}: NaN loss!")
                continue

            tra_loss.backward()
            
            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            
            opti.step()
        
        # 【修复】在每个batch后调用学习率调度器的step()（适用于OneCycleLR）
        # OneCycleLR需要每个batch调用一次step()
        if exp_lr_scheduler is not None and isinstance(exp_lr_scheduler, torch.optim.lr_scheduler.OneCycleLR):
            exp_lr_scheduler.step()
        
        if ema is not None:
            ema.update()

        # 【修复】只有在没有NaN的情况下才添加到结果列表
        ture_train.extend(tra_y.cpu().detach().numpy())
        pre_train.extend(tra_y_pre.cpu().detach().numpy())

        if batch_env_info is not None:
            train_env_info.extend(batch_env_info.cpu().numpy())

        with torch.no_grad():
            train_running_loss += tra_loss.item()
    
    # 计算训练时间
    batch_time = time.time() - batch_time_start

    train_env_array = np.array(train_env_info) if train_env_info else None
    train_Pearson, train_MAE = calculate_strategy_metrics(
        ture_train, pre_train, config.predata_type, train_env_array
    )
    # 【修复】改为除以batch数量，得到真正的平均loss
    train_loss = train_running_loss / len(trainloader)

    # 验证阶段
    model.eval()
    ture_valid, pre_valid = [], []
    valid_env_info = []
    valid_running_loss = 0

    with torch.no_grad():
        for val_j, batch_data in enumerate(validloader):
            if len(batch_data[0]) == 3:
                val_inputs, val_y = batch_data
                val_genotype, val_environment, batch_env_info = val_inputs
                batch_env_info = batch_env_info.to(device)
            else:
                val_inputs, val_y = batch_data
                val_genotype, val_environment = val_inputs
                batch_env_info = None
            
            val_genotype = val_genotype.to(device, non_blocking=True)
            val_environment = val_environment.to(device, non_blocking=True)
            val_y = val_y.to(device, non_blocking=True)

            # 验证阶段也可以使用混合精度
            if use_amp:
                with autocast():
                    val_y_pre = model((val_genotype, val_environment))
                    
                    if config.predata_type == "predata2" and batch_env_info is not None:
                        val_loss = calculate_environment_aware_r2_loss(
                            val_y_pre, val_y, batch_env_info
                        )
                    else:
                        val_loss = loss_fn(val_y_pre, val_y)
            else:
                val_y_pre = model((val_genotype, val_environment))
                
                if config.predata_type == "predata2" and batch_env_info is not None:
                    val_loss = calculate_environment_aware_r2_loss(
                        val_y_pre, val_y, batch_env_info
                    )
                else:
                    val_loss = loss_fn(val_y_pre, val_y)

            ture_valid.extend(val_y.cpu().detach().numpy())
            pre_valid.extend(val_y_pre.cpu().detach().numpy())

            if batch_env_info is not None:
                valid_env_info.extend(batch_env_info.cpu().numpy())

            valid_running_loss += val_loss.item()

        valid_env_array = np.array(valid_env_info) if valid_env_info else None
        valid_Pearson, valid_MAE = calculate_strategy_metrics(
            ture_valid, pre_valid, config.predata_type, valid_env_array
        )
        # 【修复】改为除以batch数量，得到真正的平均loss
        valid_loss = valid_running_loss / len(validloader)

    strategy_info = ""
    if config.predata_type == "predata2" and train_env_array is not None:
        strategy_info = "[1-R²环境内均值损失+环境内平均Pearson评估]"
    
    # 添加训练时间信息
    time_info = f"[{batch_time:.1f}s]"
    
    if strategy_info:
        logger.info(
            f"epoch: {epoch + 1}/{config.epochs} {time_info} {strategy_info}  "
            f"train_loss: {train_loss:.5g}   train_Pearson: {train_Pearson:.5g}   train_MAE: {train_MAE:.5g}   "
            f"val_loss: {valid_loss:.5g}   val_Pearson: {valid_Pearson:.5g}   val_MAE: {valid_MAE:.5g}"
        )
    else:
        logger.info(
            f"epoch: {epoch + 1}/{config.epochs} {time_info}  "
            f"train_loss: {train_loss:.5g}   train_Pearson: {train_Pearson:.5g}   train_MAE: {train_MAE:.5g}   "
            f"val_loss: {valid_loss:.5g}   val_Pearson: {valid_Pearson:.5g}   val_MAE: {valid_MAE:.5g}"
        )
    
    # 【修复】在epoch结束后调用学习率调度器的step()（适用于StepLR等epoch-based scheduler）
    # 对于OneCycleLR，已经在每个batch后调用了，这里不需要重复调用
    if exp_lr_scheduler is not None and not isinstance(exp_lr_scheduler, torch.optim.lr_scheduler.OneCycleLR):
        exp_lr_scheduler.step()

    return train_Pearson, train_MAE, valid_loss, valid_Pearson, valid_MAE
