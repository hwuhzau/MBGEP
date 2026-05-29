import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


class Mydataset_gxe_optimized(Dataset):
    """基础版数据集，返回 (genotype, environment) 以及标签"""

    def __init__(self, genotype, environment, y):
        self.genotype = genotype
        self.environment = environment
        self.y = y

    def __getitem__(self, item):
        g = torch.from_numpy(np.array(self.genotype[item]).astype(np.float32))
        e = torch.from_numpy(np.array(self.environment[item]).astype(np.float32))
        y = torch.from_numpy(np.array(self.y[item]).astype(np.float32))
        return (g, e), y

    def __len__(self):
        return len(self.genotype)


class DataLoaderWithEnvInfo:
    """包装 DataLoader，附带环境信息"""

    def __init__(self, dataloader, env_info=None):
        self.dataloader = dataloader
        self.env_info = env_info

    def __iter__(self):
        return iter(self.dataloader)

    def __len__(self):
        return len(self.dataloader)

    @property
    def dataset(self):
        return self.dataloader.dataset


def build_dataloader(genotype, environment, y, env_info, batch_size, shuffle=False):
    dataset = Mydataset_gxe_optimized(genotype, environment, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return DataLoaderWithEnvInfo(loader, env_info)


def _safe_standardize_env(env_data, logger):
    """
    对环境数据进行标准化，安全处理零方差列。
    StandardScaler 遇到标准差为 0 的列会产生 NaN（0/0），
    此函数将零方差列的标准差视为 1，避免 NaN 的产生。
    """
    env_vals = env_data.iloc[:, 2:].values.astype(np.float32)

    mean = np.nanmean(env_vals, axis=0)
    std  = np.nanstd(env_vals, axis=0)

    # ✅ 关键修复：标准差为 0 的列不做除法，直接置为 0（减均值后除以1）
    zero_std_mask = std < 1e-8
    if zero_std_mask.any():
        zero_std_cols = env_data.iloc[:, 2:].columns[zero_std_mask].tolist()
        logger.warning(f"环境数据中发现 {zero_std_mask.sum()} 个零方差列（已安全处理，不产生NaN）: {zero_std_cols}")
    std[zero_std_mask] = 1.0

    env_vals = (env_vals - mean) / std

    # 兜底：将任何残余的 NaN / Inf 替换为 0
    nan_count = np.isnan(env_vals).sum() + np.isinf(env_vals).sum()
    if nan_count > 0:
        logger.warning(f"环境数据标准化后仍有 {nan_count} 个 NaN/Inf，已替换为 0")
    env_vals = np.nan_to_num(env_vals, nan=0.0, posinf=0.0, neginf=0.0)

    env_data = env_data.copy()
    env_data.iloc[:, 2:] = env_vals
    return env_data


def load_and_prepare_data(config, logger):
    """加载并整体标准化数据（保留空值，后续再清理）"""
    snp_data = np.load(f'../Data/snp_dure.npy')
    pheno_data = pd.read_csv(f'../Data/pheno.csv')
    env_data = pd.read_csv(f'../Data/env.csv')

    pheno_scaler = StandardScaler()
    pheno_data[config.y_name] = pheno_scaler.fit_transform(pheno_data[[config.y_name]])

    # ✅ 修复：使用安全标准化替代直接 StandardScaler，避免零方差列产生 NaN
    env_data = _safe_standardize_env(env_data, logger)

    n_materials, snp_channels, n_snps = snp_data.shape
    n_total_records = len(pheno_data)
    n_environments = n_total_records // n_materials

    config.snp_len = n_snps
    config.snp_channels = snp_channels
    config.n_materials = n_materials
    config.n_environments = n_environments

    material_ids = pheno_data.iloc[:, 0].unique()[:n_materials]
    environment_ids = sorted(pheno_data.iloc[:, 1].unique())

    actual_n_envs = len(environment_ids)
    if actual_n_envs != n_environments:
        n_environments = actual_n_envs
        config.n_environments = n_environments

    valid_pheno = pheno_data[pheno_data.iloc[:, 0].isin(material_ids)]
    max_possible_samples = n_materials * n_environments

    logger.info(f'原始数据大小 - SNP: {snp_data.shape}, 表型: {pheno_data.shape}, 环境: {env_data.shape}')
    logger.info(f'基本信息 - 材料数量: {n_materials}, 环境数量: {n_environments}')
    logger.info(f'理论最大样本数: {max_possible_samples}')

    genotypes, environments, phenotypes = [], [], []
    material_indices, environment_indices = [], []

    for i, material_id in enumerate(material_ids):
        material_snp = snp_data[i]
        for j, env_id in enumerate(environment_ids):
            pheno_row = valid_pheno[(valid_pheno.iloc[:, 0] == material_id) &
                                    (valid_pheno.iloc[:, 1] == env_id)]
            if len(pheno_row) > 0:
                env_features = env_data[env_data.iloc[:, 0] == env_id].iloc[:, 2:].values
                pheno_value = pheno_row[config.y_name].values[0]
                genotypes.append(material_snp)
                environments.append(env_features)
                phenotypes.append(pheno_value)
                material_indices.append(i)
                environment_indices.append(j)

    genotypes = np.array(genotypes)
    environments = np.array(environments)
    phenotypes = np.array(phenotypes)
    material_indices = np.array(material_indices)
    environment_indices = np.array(environment_indices)

    if len(environments) > 0:
        config.env_timesteps = environments.shape[1]
        config.env_features = environments.shape[2]

    total_samples = len(phenotypes)
    nan_count = pd.isna(phenotypes).sum()
    zero_count = (phenotypes == 0).sum() if not pd.isna(phenotypes).all() else 0
    valid_count = total_samples - nan_count - zero_count

    logger.info(f'数据质量统计 - 总样本: {total_samples}, 空值: {nan_count}, 零值: {zero_count}, 有效值: {valid_count}')
    logger.info(f'SNP位点数: {genotypes.shape[2]}, 环境特征维度: {environments.shape[1:]}')
    logger.info(f'模型配置参数 - SNP通道数: {config.snp_channels}, SNP长度: {config.snp_len}, '
                f'环境时间步: {config.env_timesteps}, 环境特征数: {config.env_features}')

    return genotypes, environments, phenotypes, material_indices, environment_indices, material_ids, environment_ids


def clean_data_splits(train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
                      train_env_info, valid_env_info, test_env_info, logger):
    """剔除空值或零值样本"""
    orig_train, orig_valid, orig_test = len(train_y), len(valid_y), len(test_y)
    logger.info(f'数据划分结果 - 训练集: {orig_train}, 验证集: {orig_valid}, 测试集: {orig_test}')

    def _clean(g, e, y, env_info):
        mask = ~pd.isna(y) & (y != 0)
        g, e, y = g[mask], e[mask], y[mask]
        env_info = env_info[mask] if env_info is not None else None
        return g, e, y, env_info

    train_g, train_e, train_y, train_env_info = _clean(train_g, train_e, train_y, train_env_info)
    valid_g, valid_e, valid_y, valid_env_info = _clean(valid_g, valid_e, valid_y, valid_env_info)
    test_g, test_e, test_y, test_env_info = _clean(test_g, test_e, test_y, test_env_info)

    logger.info(f'剔除空值数据划分结果 - 训练集: {len(train_y)}, 验证集: {len(valid_y)}, 测试集: {len(test_y)}')
    return (train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
            train_env_info, valid_env_info, test_env_info)


def filter_valid_samples(genotypes, environments, phenotypes, material_indices, environment_indices,
                         logger, tag):
    """仅保留标签有效（非NaN且非0）的样本，避免后续划分出现空集"""
    valid_mask = (~np.isnan(phenotypes)) & (phenotypes != 0)
    valid_count = int(valid_mask.sum())
    total_count = len(phenotypes)

    if valid_count == 0:
        raise ValueError(f"{tag}: 无有效样本可用于划分，请检查表型数据")

    dropped = total_count - valid_count
    if dropped > 0:
        logger.info(f"{tag}: 跳过 {dropped} 个无效样本（NaN/0），保留 {valid_count} 个有效样本")

    return (genotypes[valid_mask],
            environments[valid_mask],
            phenotypes[valid_mask],
            material_indices[valid_mask],
            environment_indices[valid_mask])


def predata1_optimized(config, logger, num_workers=None):
    """策略1：完全随机划分"""
    (genotypes, environments, phenotypes, material_indices, environment_indices,
     material_ids, environment_ids) = load_and_prepare_data(config, logger)

    logger.info('策略1: 完全随机划分（基础版）')
    np.random.seed(config.seed)
    indices = np.random.permutation(len(phenotypes))
    genotypes, environments, phenotypes = genotypes[indices], environments[indices], phenotypes[indices]
    environment_indices = environment_indices[indices]

    s1, s2 = int(len(phenotypes) * 0.8), int(len(phenotypes) * 0.9)
    train_g, valid_g, test_g = genotypes[:s1], genotypes[s1:s2], genotypes[s2:]
    train_e, valid_e, test_e = environments[:s1], environments[s1:s2], environments[s2:]
    train_y, valid_y, test_y = phenotypes[:s1], phenotypes[s1:s2], phenotypes[s2:]
    train_env_info = environment_indices[:s1]
    valid_env_info = environment_indices[s1:s2]
    test_env_info = environment_indices[s2:]

    (train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
     train_env_info, valid_env_info, test_env_info) = clean_data_splits(
        train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
        train_env_info, valid_env_info, test_env_info, logger)

    train_dl = build_dataloader(train_g, train_e, train_y, train_env_info, config.train_batch, shuffle=True)
    valid_dl = build_dataloader(valid_g, valid_e, valid_y, valid_env_info, config.valid_batch)
    test_dl = build_dataloader(test_g, test_e, test_y, test_env_info, len(test_y))
    return train_dl, valid_dl, test_dl


def predata2_optimized(config, logger, num_workers=None):
    """策略2：基于材料划分"""
    (genotypes, environments, phenotypes, material_indices, environment_indices,
     material_ids, environment_ids) = load_and_prepare_data(config, logger)

    logger.info('策略2: 基于材料划分（基础版）')
    unique_materials = np.unique(material_indices)
    np.random.seed(config.seed)
    np.random.shuffle(unique_materials)

    s1, s2 = int(len(unique_materials) * 0.8), int(len(unique_materials) * 0.9)
    train_materials = unique_materials[:s1]
    valid_materials = unique_materials[s1:s2]
    test_materials = unique_materials[s2:]

    logger.info(f'材料划分 - 训练: {len(train_materials)}, 验证: {len(valid_materials)}, 测试: {len(test_materials)}')

    train_mask = np.isin(material_indices, train_materials)
    valid_mask = np.isin(material_indices, valid_materials)
    test_mask = np.isin(material_indices, test_materials)

    train_g, train_e, train_y = genotypes[train_mask], environments[train_mask], phenotypes[train_mask]
    valid_g, valid_e, valid_y = genotypes[valid_mask], environments[valid_mask], phenotypes[valid_mask]
    test_g, test_e, test_y = genotypes[test_mask], environments[test_mask], phenotypes[test_mask]

    train_env_info = environment_indices[train_mask]
    valid_env_info = environment_indices[valid_mask]
    test_env_info = environment_indices[test_mask]

    (train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
     train_env_info, valid_env_info, test_env_info) = clean_data_splits(
        train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
        train_env_info, valid_env_info, test_env_info, logger)

    train_dl = build_dataloader(train_g, train_e, train_y, train_env_info, config.train_batch, shuffle=True)
    valid_dl = build_dataloader(valid_g, valid_e, valid_y, valid_env_info, config.valid_batch)
    test_dl = build_dataloader(test_g, test_e, test_y, test_env_info, len(test_y))
    return train_dl, valid_dl, test_dl


def predata3_optimized(config, logger, num_workers=None):
    """策略3：基于环境划分"""
    (genotypes, environments, phenotypes, material_indices, environment_indices,
     material_ids, environment_ids) = load_and_prepare_data(config, logger)

    (genotypes, environments, phenotypes, material_indices, environment_indices) = filter_valid_samples(
        genotypes, environments, phenotypes, material_indices, environment_indices, logger, "策略3")

    logger.info('策略3: 基于环境划分（独占环境）')
    unique_environments = np.unique(environment_indices)
    np.random.seed(config.seed)
    np.random.shuffle(unique_environments)

    n_envs = len(unique_environments)
    if n_envs < 3:
        raise ValueError(f"可用环境数({n_envs})不足，无法进行8:1:1划分")

    test_envs = 1
    valid_envs = 2
    train_envs = n_envs - test_envs - valid_envs

    train_environments = unique_environments[:train_envs]
    valid_environments = unique_environments[train_envs:train_envs + valid_envs]
    test_environments = unique_environments[train_envs + valid_envs:]

    logger.info(f'环境划分 - 训练: {len(train_environments)}, 验证: {len(valid_environments)}, 测试: {len(test_environments)}')

    train_mask = np.isin(environment_indices, train_environments)
    valid_mask = np.isin(environment_indices, valid_environments)
    test_mask = np.isin(environment_indices, test_environments)

    train_g, train_e, train_y = genotypes[train_mask], environments[train_mask], phenotypes[train_mask]
    valid_g, valid_e, valid_y = genotypes[valid_mask], environments[valid_mask], phenotypes[valid_mask]
    test_g, test_e, test_y = genotypes[test_mask], environments[test_mask], phenotypes[test_mask]

    train_env_info = environment_indices[train_mask]
    valid_env_info = environment_indices[valid_mask]
    test_env_info = environment_indices[test_mask]

    (train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
     train_env_info, valid_env_info, test_env_info) = clean_data_splits(
        train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
        train_env_info, valid_env_info, test_env_info, logger)

    train_dl = build_dataloader(train_g, train_e, train_y, train_env_info, config.train_batch, shuffle=True)
    valid_dl = build_dataloader(valid_g, valid_e, valid_y, valid_env_info, config.valid_batch)
    test_dl = build_dataloader(test_g, test_e, test_y, test_env_info, len(test_y))
    return train_dl, valid_dl, test_dl


def predata4_optimized(config, logger, num_workers=None):
    """策略4：环境+材料双重划分"""
    (genotypes, environments, phenotypes, material_indices, environment_indices,
     material_ids, environment_ids) = load_and_prepare_data(config, logger)

    (genotypes, environments, phenotypes, material_indices, environment_indices) = filter_valid_samples(
        genotypes, environments, phenotypes, material_indices, environment_indices, logger, "策略4")

    logger.info('策略4: 严格基于环境和材料划分（独占组合）')
    unique_environments = np.unique(environment_indices)
    np.random.seed(config.seed)
    np.random.shuffle(unique_environments)

    n_envs = len(unique_environments)
    if n_envs < 3:
        raise ValueError(f"可用环境数({n_envs})不足，无法进行划分")

    test_envs = 1
    valid_envs = 2
    train_envs = n_envs - test_envs - valid_envs

    train_environments = unique_environments[:train_envs]
    valid_environments = unique_environments[train_envs:train_envs + valid_envs]
    test_environments = unique_environments[train_envs + valid_envs:]

    env_idx = environment_indices
    mat_idx = material_indices

    def material_candidates(env_subset):
        mask = np.isin(env_idx, env_subset)
        return np.unique(mat_idx[mask])

    valid_candidates = set(material_candidates(valid_environments))
    test_candidates = set(material_candidates(test_environments))
    train_candidates = set(material_candidates(train_environments))

    unique_materials = np.unique(mat_idx)
    np.random.shuffle(unique_materials)
    target_valid = max(1, int(len(unique_materials) * 0.2))
    target_test = max(1, int(len(unique_materials) * 0.2))

    def select_from_pool(pool, candidates, target):
        selected = []
        remaining = []
        for m in pool:
            if m in candidates and len(selected) < target:
                selected.append(m)
            else:
                remaining.append(m)
        if not selected and candidates:
            selected = list(candidates)
            remaining = [m for m in remaining if m not in selected]
        return np.array(selected if selected else list(candidates), dtype=mat_idx.dtype), remaining

    pool = list(unique_materials)
    valid_materials, pool = select_from_pool(pool, valid_candidates, target_valid)
    test_materials, pool = select_from_pool(pool, test_candidates, target_test)
    train_materials = np.array([m for m in pool if m in train_candidates], dtype=mat_idx.dtype)
    if len(train_materials) == 0:
        train_materials = np.array(list(train_candidates), dtype=mat_idx.dtype)

    logger.info(f'环境划分 - 训练: {len(train_environments)}, 验证: {len(valid_environments)}, 测试: {len(test_environments)}')
    logger.info(f'材料划分 - 训练: {len(train_materials)}, 验证: {len(valid_materials)}, 测试: {len(test_materials)}')

    train_mask = np.isin(env_idx, train_environments) & np.isin(mat_idx, train_materials)
    valid_mask = np.isin(env_idx, valid_environments) & np.isin(mat_idx, valid_materials)
    test_mask = np.isin(env_idx, test_environments) & np.isin(mat_idx, test_materials)

    if valid_mask.sum() == 0 or test_mask.sum() == 0:
        logger.warning('策略4: 验证/测试为空，退回仅基于环境的划分')
        train_mask = np.isin(env_idx, train_environments)
        valid_mask = np.isin(env_idx, valid_environments)
        test_mask = np.isin(env_idx, test_environments)

    train_g, train_e, train_y = genotypes[train_mask], environments[train_mask], phenotypes[train_mask]
    valid_g, valid_e, valid_y = genotypes[valid_mask], environments[valid_mask], phenotypes[valid_mask]
    test_g, test_e, test_y = genotypes[test_mask], environments[test_mask], phenotypes[test_mask]

    train_env_info = env_idx[train_mask]
    valid_env_info = env_idx[valid_mask]
    test_env_info = env_idx[test_mask]

    (train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
     train_env_info, valid_env_info, test_env_info) = clean_data_splits(
        train_g, train_e, train_y, valid_g, valid_e, valid_y, test_g, test_e, test_y,
        train_env_info, valid_env_info, test_env_info, logger)

    train_dl = build_dataloader(train_g, train_e, train_y, train_env_info, config.train_batch, shuffle=True)
    valid_dl = build_dataloader(valid_g, valid_e, valid_y, valid_env_info, config.valid_batch)
    test_dl = build_dataloader(test_g, test_e, test_y, test_env_info, len(test_y))
    return train_dl, valid_dl, test_dl