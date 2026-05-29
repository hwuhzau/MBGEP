"""
优化的训练脚本 - 清理版
移除了：
1. SWA相关代码
2. 自适应损失函数
3. larger_batch参数
4. auto_adjust_model_capacity函数（参数直接在config中设置）
"""

from torch.optim import lr_scheduler
import time
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error
from utils import *
from utils import EarlyStopping
from config import Config
import random
import warnings
import torch.nn as nn

warnings.filterwarnings("ignore")

# 导入优化的模块
from fit import fit
from predata import (
    predata1_optimized, predata2_optimized,
    predata3_optimized, predata4_optimized
)

from model2 import create_gep_model as my_model

# 混合精度训练
from torch.cuda.amp import GradScaler

try:
    from torch_ema import ExponentialMovingAverage
    HAS_EMA = True
except ImportError:
    HAS_EMA = False
    print("Warning: torch_ema not installed. 安装: pip install torch-ema")


def get_optimized_loss(predata_type):
    if predata_type == "predata1":
        return nn.SmoothL1Loss()
    elif predata_type == "predata2":
        return nn.HuberLoss(delta=1.0)
    elif predata_type == "predata3":
        return nn.L1Loss()
    elif predata_type == "predata4":
        return nn.MSELoss()
    else:
        return nn.SmoothL1Loss()


def evaluate_by_strategy(y_true, y_pred, predata_type, logger, env_info=None):
    """根据策略计算对应的评估指标"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_true) | np.isinf(y_pred))

    if valid_mask.sum() < 2:
        logger.warning(f'有效样本不足({valid_mask.sum()})，无法计算Pearson')
        return 0.0, float('inf')

    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]

    if np.std(y_true_valid) < 1e-8 or np.std(y_pred_valid) < 1e-8:
        logger.warning(f'数据方差不足，无法计算Pearson')
        return 0.0, mean_absolute_error(y_true_valid, y_pred_valid)

    overall_pearson, _ = pearsonr(y_true_valid, y_pred_valid)
    overall_mae = mean_absolute_error(y_true_valid, y_pred_valid)

    if predata_type == "predata1":
        logger.info(f'策略1评估 - Pearson: {overall_pearson:.4f}, MAE: {overall_mae:.4f}')
        return overall_pearson, overall_mae

    elif predata_type == "predata2":
        if env_info is not None:
            env_pearson_scores = []
            unique_envs = np.unique(env_info)
            logger.info(f'策略2环境内Pearson计算 - 共{len(unique_envs)}个环境')

            for env in unique_envs:
                env_mask = env_info == env
                env_samples = np.sum(env_mask)
                if env_samples >= 5:
                    env_pearson, _ = pearsonr(y_true[env_mask], y_pred[env_mask])
                    env_pearson_scores.append(env_pearson)
                    logger.info(f'  环境{env}: Pearson={env_pearson:.4f} (样本数:{env_samples})')
                else:
                    logger.info(f'  环境{env}: 样本数不足({env_samples}<5)，跳过')

            if env_pearson_scores:
                avg_env_pearson = np.mean(env_pearson_scores)
                logger.info(f'策略2评估 - 环境内平均Pearson: {avg_env_pearson:.4f}, 全局MAE: {overall_mae:.4f}')
                return avg_env_pearson, overall_mae
            else:
                logger.warning('策略2评估 - 无有效环境Pearson，使用整体Pearson')

        logger.info(f'策略2评估 - 整体Pearson: {overall_pearson:.4f}, 全局MAE: {overall_mae:.4f}')
        return overall_pearson, overall_mae

    elif predata_type == "predata3":
        logger.info(f'策略3评估 - Pearson: {overall_pearson:.4f}, MAE: {overall_mae:.4f}')
        return overall_pearson, overall_mae

    elif predata_type == "predata4":
        logger.info(f'策略4评估 - Pearson: {overall_pearson:.4f}, MAE: {overall_mae:.4f}')
        return overall_pearson, overall_mae

    return overall_pearson, overall_mae


def _check_dataloader_nan(dataloader, logger):
    """
    检查 DataLoader 前几个 batch 是否含有 NaN / Inf。
    只检查头部，不遍历全部数据。
    """
    for batch_idx, batch_data in enumerate(dataloader):
        if batch_idx >= 3:
            break
        inputs, labels = batch_data

        tensors = inputs if isinstance(inputs, (list, tuple)) else [inputs]
        for i, t in enumerate(tensors):
            if isinstance(t, torch.Tensor):
                if torch.isnan(t).any():
                    logger.warning(f"⚠️ 输入数据 input[{i}] 在 batch {batch_idx} 含有 NaN！请检查数据预处理。")
                if torch.isinf(t).any():
                    logger.warning(f"⚠️ 输入数据 input[{i}] 在 batch {batch_idx} 含有 Inf！请检查数据预处理。")

        if torch.isnan(labels).any():
            logger.warning(f"⚠️ 标签 y 在 batch {batch_idx} 含有 NaN！")

    logger.info("数据 NaN 检查完成")


def _build_scheduler(opti, train_dl, config, use_warmup, max_lr):
    """根据参数构建学习率调度器"""
    if use_warmup:
        warmup_epochs = min(10, config.epochs // 10)
        total_steps = len(train_dl) * config.epochs
        warmup_steps = len(train_dl) * warmup_epochs
        scheduler = lr_scheduler.OneCycleLR(
            opti,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos',
            div_factor=25.0,
            final_div_factor=1e4
        )
        return scheduler, f"OneCycleLR (warmup_epochs={warmup_epochs})"
    else:
        scheduler = lr_scheduler.StepLR(opti, step_size=30, gamma=0.1)
        return scheduler, "StepLR"


def my_train_optimized(
    file_load, y_name, myseed=1, predata="predata3",
    use_ema=True, use_warmup=True,
    use_amp=True,
    num_workers=4,
    use_early_stop=True,
    group_sizes=None
):
    # 设置随机种子
    seed = myseed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 初始化配置
    config = Config(file_load, y_name, myseed)
    config.file_load = file_load
    config.y_name = y_name
    config.predata_type = predata
    config.seed = myseed
    if group_sizes is not None:
        config.group_sizes = group_sizes

    # 创建日志记录器
    logger = bulit_logger(f'{config.path}/train.log')
    logger.info("=" * 80)
    logger.info("训练开始")
    logger.info("=" * 80)
    config.print_params(logger.info)

    # 数据加载
    logger.info("=" * 30)
    logger.info("数据加载中...")

    if predata == "predata1":
        train_dl, valid_dl, test_dl = predata1_optimized(config, logger, num_workers)
    elif predata == "predata2":
        train_dl, valid_dl, test_dl = predata2_optimized(config, logger, num_workers)
    elif predata == "predata3":
        train_dl, valid_dl, test_dl = predata3_optimized(config, logger, num_workers)
    elif predata == "predata4":
        train_dl, valid_dl, test_dl = predata4_optimized(config, logger, num_workers)
    else:
        raise ValueError(f"不支持的预处理类型: {predata}")

    logger.info("=" * 30)

    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # ✅ 检查数据是否含 NaN（在进入训练循环前只需检查一次）
    _check_dataloader_nan(train_dl, logger)

    # 训练循环
    logger.info("=" * 30)
    logger.info("训练阶段")
    logger.info("=" * 30)

    time_start = time.time()

    best_Pearson = -1
    best_Pearson_totrain = 0
    best_MAE_totrain = float('inf')
    best_Pearson_toepoch = 0
    best_MAE = float('inf')

    max_retries = 5
    retry_count = 0
    epoch_train_Pearson = 0

    while retry_count < max_retries:
        logger.info(f"尝试第 {retry_count + 1} 次训练...")

        # ✅ Fix: 每次重试都重新初始化模型、优化器、调度器、scaler
        #    原代码只初始化一次，NaN 权重会被继承到后续重试导致必然失败
        logger.info("=" * 30)
        logger.info("模型初始化...")
        logger.info(f"[模型配置] vector_dim={config.vector_dim}, fusion_dim={config.fusion_dim}, "
                    f"embed_dim={config.embed_dim}, dropout={config.dropout_rate:.2f}")

        net = my_model(config, device=device, use_env_gating=True, verbose=False)

        loss_fn = get_optimized_loss(config.predata_type)
        logger.info(f"损失函数: {loss_fn.__class__.__name__}")

        # ✅ Fix: 重试时以 0.5 倍递减学习率，避免反复溢出
        retry_lr = config.lr * (0.5 ** retry_count)
        if retry_count > 0:
            logger.info(f"重试学习率衰减: {config.lr:.2e} -> {retry_lr:.2e}")

        opti = torch.optim.AdamW(
            net.parameters(),
            lr=retry_lr,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999)
        )
        logger.info(f"优化器: AdamW (lr={retry_lr:.2e}, weight_decay={config.weight_decay})")

        exp_lr_scheduler, sched_name = _build_scheduler(opti, train_dl, config, use_warmup, retry_lr)
        logger.info(f"学习率调度器: {sched_name}")

        ema = None
        if use_ema and HAS_EMA:
            ema = ExponentialMovingAverage(net.parameters(), decay=0.999)
            logger.info("EMA已启用 (decay=0.999)")

        # ✅ Fix: 第一次重试后禁用 AMP，排除 fp16 溢出问题
        current_use_amp = use_amp and (retry_count == 0) and torch.cuda.is_available()
        scaler = GradScaler() if current_use_amp else None
        if current_use_amp:
            logger.info("混合精度训练已启用")
        elif retry_count > 0:
            logger.info(f"重试 {retry_count + 1}: 已禁用混合精度（AMP），使用 fp32 提高数值稳定性")

        # 早停初始化
        early_stopping = None
        if use_early_stop and config.early_stop:
            early_stopping = EarlyStopping(
                patience=config.early_stop_patience,
                min_delta=config.early_stop_min_delta,
                mode="max",
                logger=logger
            )
            logger.info(f"早停已启用 - 耐心值: {config.early_stop_patience}, 最小改善: {config.early_stop_min_delta}")

        epoch_train_Pearson = 0
        for epoch_i in range(config.epochs):
            epoch_train_Pearson, epoch_train_MAE, epoch_valid_loss, epoch_valid_Pearson, epoch_valid_MAE = fit(
                epoch_i, net, train_dl, valid_dl, device, loss_fn, opti,
                exp_lr_scheduler, logger, config, ema,
                use_amp=current_use_amp, scaler=scaler
            )

            if best_Pearson < epoch_valid_Pearson:
                best_Pearson = epoch_valid_Pearson
                best_Pearson_totrain = epoch_train_Pearson
                best_MAE_totrain = epoch_train_MAE
                best_Pearson_toepoch = epoch_i
                best_MAE = epoch_valid_MAE
                is_best = True
            else:
                is_best = False

            save_model(net, config.path, is_best)

            if early_stopping is not None:
                if early_stopping(epoch_i, epoch_valid_Pearson):
                    logger.info(f"早停触发，在epoch {epoch_i + 1}停止训练")
                    break

        if epoch_train_Pearson > 0:
            break
        else:
            retry_count += 1

    if retry_count == max_retries:
        logger.info("*" * 50)
        logger.info("模型无法拟合")

    logger.info(f"best_epoch: {best_Pearson_toepoch}")
    logger.info(f"best_train_Pearson: {best_Pearson_totrain:.4f}, best_train_MAE: {best_MAE_totrain:.4f}")
    logger.info(f"best_val_Pearson: {best_Pearson:.4f}, best_val_MAE: {best_MAE:.4f}")

    time_end = time.time()
    time_sum = time_end - time_start
    logger.info('训练阶段耗时 {:.0f}分 {:.0f}秒'.format(time_sum // 60, time_sum % 60))
    logger.info("=" * 30)

    # EMA的应用
    if use_ema and HAS_EMA and ema is not None:
        logger.info("=" * 30)
        logger.info("应用EMA权重")
        with ema.average_parameters():
            torch.save(net, f'{config.path}/ema_model.pth.tar')
            net = torch.load(f'{config.path}/ema_model.pth.tar')
        logger.info("使用EMA模型进行测试")
    else:
        logger.info("模型预测阶段")
        try:
            net = torch.load(f'{config.path}/best_model.pth.tar')
            logger.info("使用最佳验证模型进行测试")
        except Exception:
            logger.info("模型训练无效，仅使用最后模型进行预测")

    time_start = time.time()

    # 测试阶段
    net.eval()
    ture_test, pre_test = [], []
    test_env_info = []

    with torch.no_grad():
        for tes_j, batch_data in enumerate(test_dl):
            if len(batch_data[0]) == 3:
                tes_inputs, tes_y = batch_data
                tes_genotype, tes_environment, batch_env_info = tes_inputs
                test_env_info.extend(batch_env_info.cpu().numpy())
            else:
                tes_inputs, tes_y = batch_data
                tes_genotype, tes_environment = tes_inputs

            tes_genotype = tes_genotype.to(device)
            tes_environment = tes_environment.to(device)
            tes_y = tes_y.to(device)

            tes_y_pre = net((tes_genotype, tes_environment))

            ture_test.extend(tes_y.cpu().detach().numpy())
            pre_test.extend(tes_y_pre.cpu().detach().numpy())

        test_env_array = np.array(test_env_info) if test_env_info else None
        test_Pearson, test_MAE = evaluate_by_strategy(
            ture_test, pre_test, config.predata_type, logger, test_env_array
        )

    config.test_pearson = test_Pearson
    config.test_mae = test_MAE

    logger.info(f'测试集Pearson相关系数: {config.test_pearson:.4f}')

    y_t, y_p = np.squeeze(np.array(ture_test)), np.squeeze(np.array(pre_test))
    save_data = pd.concat([
        pd.DataFrame(np.expand_dims(y_t, axis=1)),
        pd.DataFrame(np.expand_dims(y_p, axis=1))
    ], axis=1)
    save_data.columns = ["y_true", "y_pred"]
    save_data.to_csv(f"{config.path}/test_results_{predata}.csv", index=False)
    logger.info(f"测试结果已保存到: {config.path}/test_results_{predata}.csv")

    time_sum = time.time() - time_start
    logger.info('预测阶段耗时 {:.0f}分 {:.0f}秒'.format(time_sum // 60, time_sum % 60))

    # 记录实验结果
    log_experiment_results(config, test_Pearson, test_MAE, best_Pearson_totrain, best_MAE_totrain,
                           best_Pearson, best_MAE, best_Pearson_toepoch, time_sum, logger)

    return test_Pearson, test_MAE, config.n_materials, config.snp_len, max(best_Pearson_totrain, 0)


def log_experiment_results(config, test_Pearson, test_MAE, best_train_Pearson, best_train_MAE,
                           best_val_Pearson, best_val_MAE, best_epoch, training_time, logger):
    """记录实验结果到CSV文件"""
    import pandas as pd
    from datetime import datetime

    csv_path = f"./Output/experiment_log.csv"

    experiment_data = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'project_name': config.project_name,
        'file_load': config.file_load,
        'y_name': config.y_name,
        'predata_type': config.predata_type,
        'seed': config.seed,
        'epochs': config.epochs,
        'train_batch': config.train_batch,
        'valid_batch': config.valid_batch,
        'lr': config.lr,
        'weight_decay': config.weight_decay,
        'n_materials': getattr(config, 'n_materials', 'N/A'),
        'snp_len': getattr(config, 'snp_len', 'N/A'),
        'env_features': getattr(config, 'env_features', 'N/A'),
        'env_timesteps': getattr(config, 'env_timesteps', 'N/A'),
        'vector_dim': config.vector_dim,
        'fusion_dim': config.fusion_dim,
        'embed_dim': config.embed_dim,
        'dropout_rate': config.dropout_rate,
        'best_epoch': best_epoch,
        'best_train_Pearson': round(best_train_Pearson, 4),
        'best_train_MAE': round(best_train_MAE, 4),
        'best_val_Pearson': round(best_val_Pearson, 4),
        'best_val_MAE': round(best_val_MAE, 4),
        'test_Pearson': round(test_Pearson, 4),
        'test_MAE': round(test_MAE, 4),
        'training_time_min': round(training_time / 60, 2),
        'group_sizes': str(getattr(config, 'group_sizes', 'N/A')),
    }

    try:
        try:
            existing_df = pd.read_csv(csv_path)
            new_df = pd.concat([existing_df, pd.DataFrame([experiment_data])], ignore_index=True)
        except FileNotFoundError:
            new_df = pd.DataFrame([experiment_data])

        new_df.to_csv(csv_path, index=False)
        logger.info(f"实验结果已记录到: {csv_path}")

    except Exception as e:
        logger.error(f"记录实验结果时出错: {e}")


if __name__ == "__main__":
    my_train_optimized(
        "gaoliang", "Value", myseed=2024, predata="predata4",
        use_ema=False,
        use_warmup=True,
        use_amp=True,
        num_workers=4,
        use_early_stop=True
    )