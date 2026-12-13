import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from PIL import Image
from tqdm import tqdm
import copy
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    roc_auc_score,average_precision_score
import time
import logging
from VisualExperiment import save_roc_arrays,calculate_regression_metrics

from Spectro_CNN_models import SpectroCNN, Spectro_CNN_Fusion
# 尝试导入thop
try:
    from thop import profile

    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    print("警告: thop 未安装，无法计算FLOPs。请使用: pip install thop")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ===== 日志设置 =====
execute_time = datetime.now().strftime('%Y_%m_%d_%H_%M')
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
os.makedirs("model_path", exist_ok=True)
log_path = os.path.join(log_dir, f"train_log_{execute_time}.txt")
logging.basicConfig(filename=log_path, level=logging.INFO, filemode='w')

# ===== ROC数据保存设置 =====
roc_save_dir = os.path.join("roc_cache", "Spectro_CNN")
os.makedirs(roc_save_dir, exist_ok=True)
THOP_AVAILABLE = True

# ===== 数据集定义 =====
class CMDCDataset(Dataset):
    def __init__(self, mfcc_dir, spec_dir):
        self.data_entries = []
        self.mfcc_dir = mfcc_dir
        self.spec_dir = spec_dir

        mfcc_files = sorted([f for f in os.listdir(mfcc_dir) if f.endswith(".npy")])
        for file in mfcc_files:
            base = file.replace(".npy", "")
            img_path = os.path.join(spec_dir, base + ".png")
            if os.path.exists(img_path):
                label = 1 if "MDD" in base else 0
                self.data_entries.append((base, label))

        self.transform = transforms.Compose([
            transforms.Resize((792, 252)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data_entries)

    def __getitem__(self, idx):
        base, label = self.data_entries[idx]
        mfcc = np.load(os.path.join(self.mfcc_dir, base + ".npy")).astype(np.float32)
        mfcc = torch.from_numpy(mfcc).squeeze(0).flatten()
        image = Image.open(os.path.join(self.spec_dir, base + ".png")).convert('L')
        image = self.transform(image)
        return mfcc, image, torch.tensor(label, dtype=torch.long)

def printResult(all_trues, all_predicted, all_scores=None, complexity_info=None, seed=None):
    # 计算分类指标
    accuracy = accuracy_score(all_trues, all_predicted)
    precision = precision_score(all_trues, all_predicted, average='binary')  # 二分类
    recall = recall_score(all_trues, all_predicted, average='binary')
    f1 = f1_score(all_trues, all_predicted, average='binary')

    # 计算AUROC和AUPRC
    auroc = roc_auc_score(all_trues, all_scores) if all_scores is not None else None
    auprc = average_precision_score(all_trues, all_scores) if all_scores is not None else None

    # 计算回归指标（如果提供了分数）
    regression_metrics = None
    if all_scores is not None:
        regression_metrics = calculate_regression_metrics(all_trues, all_predicted, all_scores)

    # 打印分类指标
    print('-' * 35)
    print('CLASSIFICATION METRICS:')
    print(f'Accuracy  : {accuracy:.4f}')
    print(f'Precision : {precision:.4f}')
    print(f'Recall    : {recall:.4f}')
    print(f'F1 Score  : {f1:.4f}')
    if auroc is not None:
        print(f'AUROC     : {auroc:.4f}')
    if auprc is not None:
        print(f'AUPRC     : {auprc:.4f}')

    # 打印回归指标（如果可用）
    if regression_metrics:
        print('-' * 35)
        print('REGRESSION METRICS:')
        print(f'MAE       : {regression_metrics["MAE"]:.4f}')
        print(f'MSE       : {regression_metrics["MSE"]:.4f}')
        print(f'RMSE      : {regression_metrics["RMSE"]:.4f}')
        print(f'RRMSE     : {regression_metrics["RRMSE"]:.4f}')

    print('-' * 35)

    # 打印模型复杂度指标
    if complexity_info:
        print('\nMODEL COMPLEXITY:')
        print('-' * 35)
        print(f'Total Parameters(M) : {complexity_info["Params (M)"]:,}M')
        if 'FLOPs' in complexity_info and isinstance(complexity_info['FLOPs'], (int, float)):
            print(f'FLOPs (G)       : {complexity_info["FLOPs (G)"]:.2f} G')
        else:
            print(f'FLOPs           : {complexity_info["FLOPs"]}')
        if 'Inference (ms/sample)' in complexity_info:
            print(f'Inference Time  : {complexity_info["Inference (ms/sample)"]:.3f} ms')
            # print(f'FPS             : {complexity_info["FPS (sample/s)"]:.1f}')
        print('-' * 35)

    # 打印详细分类报告
    print("\nClassification Report:\n")
    print(classification_report(all_trues, all_predicted, target_names=["Non-Depressed", "Depressed"], digits=3))

    # 记录日志
    logging.info('-' * 35)
    logging.info('CLASSIFICATION METRICS:')
    logging.info(f'Accuracy  : {accuracy:.4f}')
    logging.info(f'Precision : {precision:.4f}')
    logging.info(f'Recall    : {recall:.4f}')
    logging.info(f'F1 Score  : {f1:.4f}')
    if auroc is not None:
        logging.info(f'AUROC     : {auroc:.4f}')
    if auprc is not None:
        logging.info(f'AUPRC     : {auprc:.4f}')

    # 记录回归指标
    if regression_metrics:
        logging.info('-' * 35)
        logging.info('REGRESSION METRICS:')
        logging.info(f'MSE       : {regression_metrics["MSE"]:.4f}')
        logging.info(f'RMSE      : {regression_metrics["RMSE"]:.4f}')
        logging.info(f'MAE       : {regression_metrics["MAE"]:.4f}')
        logging.info(f'RRMSE     : {regression_metrics["RRMSE"]:.4f}')

    logging.info('-' * 35)

    # 记录详细分类报告
    logging.info("\nClassification Report:\n" + classification_report(all_trues, all_predicted,
                                                                      target_names=["Non-Depressed", "Depressed"],
                                                                      digits=3))

    # ==============保存计算P值所需东西================
    metrics = {
        "seed": seed,
        "acc": float(accuracy_score(all_trues, all_predicted)),
        "f1_macro": float(f1_score(all_trues, all_predicted, average="macro")),
        "precision_macro": float(precision_score(all_trues, all_predicted, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(all_trues, all_predicted, average="macro", zero_division=0)),
        "auroc": float(auroc) if auroc is not None else None,
        "auprc": float(auprc) if auprc is not None else None,
    }
    return metrics

# ===== ROC数据保存函数 =====
def save_roc_arrays(save_dir, model_tag, split_tag, y_true, y_score, y_pred=None, seed=None):
    '''
    保存测试结果
    '''
    os.makedirs(save_dir, exist_ok=True)

    fname_parts = [model_tag, split_tag]
    if seed is not None:
        fname_parts.append(f"seed{seed}")
    fname = "_".join(fname_parts) + ".npz"

    save_path = os.path.join(save_dir, fname)

    payload = {
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_score": np.asarray(y_score, dtype=np.float32),
    }
    if y_pred is not None:
        payload["y_pred"] = np.asarray(y_pred, dtype=np.int64)

    np.savez_compressed(save_path, **payload)
    print(f">>> ROC数据已保存: {save_path}")
    logging.info(f"ROC数据已保存: {save_path}")


# ===== 评估函数（带概率） =====
def evaluate_with_prob(model_cnn, model_dnd, loader, device):
    '''
    评估模型并返回预测概率
    '''
    model_cnn.eval()
    model_dnd.eval()
    y_true, y_pred, y_scores = [], [], []

    with torch.no_grad():
        for mfcc, spec, label in loader:
            mfcc, spec = mfcc.to(device), spec.to(device)
            spec_feat = model_cnn(spec)
            output = model_dnd(mfcc, spec_feat)

            # 获取预测概率
            probs = torch.softmax(output, dim=1)
            preds = torch.argmax(output, dim=1)

            y_pred.extend(preds.cpu().numpy())
            y_true.extend(label.cpu().numpy())
            y_scores.extend(probs.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)
    return y_true, y_pred, y_scores

def calculate_metrics(y_true, y_pred, y_scores):
    """计算所有指标"""
    acc = accuracy_score(y_true, y_pred)

    # 二分类指标
    pre_1 = precision_score(y_true, y_pred, pos_label=1)
    rec_1 = recall_score(y_true, y_pred, pos_label=1)
    f1_1 = f1_score(y_true, y_pred, pos_label=1)
    pre_0 = precision_score(y_true, y_pred, pos_label=0)
    rec_0 = recall_score(y_true, y_pred, pos_label=0)
    f1_0 = f1_score(y_true, y_pred, pos_label=0)

    # AUC指标
    auc = roc_auc_score(y_true, y_scores)
    auprc = average_precision_score(y_true, y_scores)

    # 回归指标
    regression_metrics = calculate_regression_metrics(y_true, y_pred, y_scores)

    return {
        'acc': acc,
        'pre_1': pre_1, 'rec_1': rec_1, 'f1_1': f1_1,
        'pre_0': pre_0, 'rec_0': rec_0, 'f1_0': f1_0,
        'auc': auc, 'auprc': auprc,
        'regression': regression_metrics
    }

def model_complexity_simple(model, example_input, device=None, warmup=20, iters=100, use_thop=True):
    """计算模型复杂度"""
    if device is None:
        device = next(model.parameters()).device

    # 处理多输入的情况
    def to_device(x):
        if torch.is_tensor(x):
            return x.to(device)
        return x

    if isinstance(example_input, (list, tuple)):
        inputs = tuple(to_device(x) for x in example_input)
        # 默认用第一个张量的batch当batch_size
        first = inputs[0]
        batch_size = first.shape[0] if torch.is_tensor(first) and first.dim() > 0 else 1
    else:
        inputs = (to_device(example_input),)
        batch_size = example_input.shape[0] if example_input.dim() > 0 else 1

    model.eval()

    # 1) 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    results = {
        "Total Params": total_params,
        "Trainable Params": trainable_params,
        "Params (M)": total_params / 1e6,
    }

    # 2) FLOPs
    if use_thop and THOP_AVAILABLE:
        try:
            with torch.no_grad():
                flops, _ = profile(model, inputs=inputs, verbose=False)
            results["FLOPs"] = flops
            results["FLOPs (G)"] = flops / 1e9
        except Exception as e:
            results["FLOPs"] = "N/A"
            results["FLOPs (G)"] = "N/A"
            results["FLOPs Error"] = str(e)
    else:
        results["FLOPs"] = "N/A"
        results["FLOPs (G)"] = "N/A"

    # 3) 推理时间
    with torch.inference_mode():
        # warmup
        for _ in range(warmup):
            _ = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(*inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # ms per batch

    times = np.array(times)
    if len(times) >= 10:
        times.sort()
        times = times[int(0.1 * len(times)): int(0.9 * len(times))]

    ms_per_batch = float(times.mean())
    ms_per_sample = ms_per_batch / max(batch_size, 1)

    results["Inference (ms/batch)"] = ms_per_batch
    results["Inference (ms/sample)"] = ms_per_sample
    results["FPS (sample/s)"] = 1000.0 / ms_per_sample if ms_per_sample > 0 else "N/A"

    return results
# ===== 五折训练主函数 =====
def run_five_fold(base_dir, batch_size=32, num_epochs=200, lr=0.001, random_seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    acc_list, pos_metrics, neg_metrics, auc_list = [], [], [], []
    all_fold_data = []  # 存储所有折的数据

    # 创建本次实验的ROC保存目录
    roc_experiment_dir = os.path.join(roc_save_dir, "CMDC", execute_time)
    os.makedirs(roc_experiment_dir, exist_ok=True)

    # 准备存储
    all_fold_data = []
    fold_metrics_list = []
    fold_complexity_info = None  # 存储第一折的复杂度信息
    metric_keys = ['acc', 'auc', 'auprc', 'pre_1', 'rec_1', 'f1_1', 'pre_0', 'rec_0', 'f1_0']

    for fold_index in range(1, 6):
        print(f"\n===== Fold {fold_index} =====")
        logging.info(f"===== Fold {fold_index} =====")

        fold_path = os.path.join(base_dir, f"Fold {fold_index}")
        mfcc_train = os.path.join(fold_path, "mfcc", "train")
        mfcc_test = os.path.join(fold_path, "mfcc", "test")
        spec_train = os.path.join(fold_path, "spectrogram", "train")
        spec_test = os.path.join(fold_path, "spectrogram", "test")

        train_dataset = CMDCDataset(mfcc_train, spec_train)
        test_dataset = CMDCDataset(mfcc_test, spec_test)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model_save_path = os.path.join("model_path", f"model_fold{fold_index}_epoch200.pth")

        spectro_cnn = SpectroCNN().to(device)
        fusion_model = Spectro_CNN_Fusion(mfcc_dim=35600, spectro_feat_dim=49104).to(device)
      


        if os.path.exists(model_save_path):
            print(f"Model for Fold {fold_index} already exists. Loading and skipping training...")
            logging.info(f"Model for Fold {fold_index} already exists. Loading and skipping training...")
            checkpoint = torch.load(model_save_path, map_location=device)
            spectro_cnn.load_state_dict(checkpoint["cnn"])
            fusion_model.load_state_dict(checkpoint["fusion"])
        else:
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(list(spectro_cnn.parameters()) + list(fusion_model.parameters()), lr=lr)

            for epoch in range(num_epochs):
                print(f"Epoch {epoch + 1}/{num_epochs}")
                spectro_cnn.train()
                fusion_model.train()
                for mfcc, spec, label in train_loader:
                    mfcc, spec = mfcc.to(device), spec.to(device)
                    label = label.to(device)
                    optimizer.zero_grad()
                    spec_feat = spectro_cnn(spec)
                    output = fusion_model(mfcc, spec_feat)
                    loss = criterion(output, label)
                    loss.backward()
                    optimizer.step()

            torch.save({
                "cnn": spectro_cnn.state_dict(),
                "fusion": fusion_model.state_dict()
            }, model_save_path)

        # ========== 评估并获取预测概率 ==========
        y_true, y_pred, y_scores = evaluate_with_prob(spectro_cnn, fusion_model, test_loader, device)
        # 存储数据
        all_fold_data.append({
            'y_true': y_true,
            'y_score': y_scores[:, 1],
            'y_pred': y_pred,
            'fold_name': fold_index
        })

        # 计算指标
        metrics = calculate_metrics(y_true, y_pred, y_scores[:, 1])
        fold_metrics_list.append(metrics)

      
        # 保存单个折的数据
        roc_save_path = os.path.join(roc_save_dir, "CMDC", execute_time)
        os.makedirs(roc_save_path, exist_ok=True)

        model_tag = f"Spectro_CNN_CMDC"

        save_roc_arrays(
            save_dir=roc_experiment_dir,
            model_tag=model_tag,
            split_tag=f"test_fold{fold_index}",
            y_true=y_true,
            y_score=y_scores[:, 1],
            y_pred=y_pred
        )
        # ========== 合并所有折的数据 ==========
    print("\n" + "=" * 60)
    print("📦 正在保存五折合并的ROC数据...")

    # 合并数据
    all_y_true = np.concatenate([d['y_true'] for d in all_fold_data])
    all_y_score = np.concatenate([d['y_score'] for d in all_fold_data])
    all_y_pred = np.concatenate([d['y_pred'] for d in all_fold_data])

    # 计算总体指标
    overall_metrics = calculate_metrics(all_y_true, all_y_pred, all_y_score)

    # 打印总体结果（包含复杂度信息）
    print("\n" + "=" * 60)
    print("📊 五折合并总体结果")
    print("=" * 60)
    printResult(
        all_y_true, all_y_pred, all_y_score,
        complexity_info=fold_complexity_info,
        seed=random_seed
    )

    # ===========保存合并数据===============
    merged_model_tag = "Spectro_CNN_CMDC_5fold_merged"
    save_roc_arrays(
        save_dir=roc_experiment_dir,
        model_tag=merged_model_tag,
        split_tag="overall",
        y_true=all_y_true,
        y_score=all_y_score,
        y_pred=all_y_pred,
        seed=random_seed
    )

    # ========== 计算统计量 ==========
    stats_data = {}

    # 各折指标
    for key in metric_keys:
        fold_values = [m[key] for m in fold_metrics_list]
        stats_data[f'fold_{key}s'] = np.array(fold_values, dtype=np.float32)
        stats_data[f'mean_{key}'] = np.float32(np.mean(fold_values))
        stats_data[f'std_{key}'] = np.float32(np.std(fold_values))

    # 回归指标（各折平均）
    reg_keys = ['MAE', 'MSE', 'RMSE', 'RRMSE']
    for key in reg_keys:
        fold_values = [m['regression'][key] for m in fold_metrics_list]
        stats_data[f'fold_{key.lower()}s'] = np.array(fold_values, dtype=np.float32)
        stats_data[f'mean_{key.lower()}'] = np.float32(np.mean(fold_values))
        stats_data[f'std_{key.lower()}'] = np.float32(np.std(fold_values))

    # 总体指标
    for key in metric_keys:
        stats_data[f'overall_{key}'] = np.float32(overall_metrics[key])

    # 总体回归指标
    for key in reg_keys:
        stats_data[f'overall_{key.lower()}'] = np.float32(overall_metrics['regression'][key])

    # 模型复杂度信息
    if fold_complexity_info:
        stats_data['complexity_info'] = fold_complexity_info

    # 元数据
    stats_data.update({
        'random_seed': random_seed,
        'execute_time': execute_time,
        'model_name': 'Spectro_CNN_CMDC'
    })

    # 保存统计文件
    stats_path = os.path.join(roc_experiment_dir, f"Spectro_CNN_CMDC_5fold_stats_seed{random_seed}.npz")
    np.savez_compressed(stats_path, **stats_data)
    print(f">>> 五折合并ROC数据已保存: {roc_experiment_dir}/{merged_model_tag}_overall_seed{random_seed}.npz")
    print(f">>> 五折统计数据已保存: {stats_path}")


    # 记录日志
    logging.info("\n" + "=" * 60)
    logging.info("五折交叉验证结果汇总")
    logging.info("=" * 60)
    for key in ['acc', 'auc', 'auprc', 'pre_1', 'rec_1', 'f1_1', 'pre_0', 'rec_0', 'f1_0']:
        mean_key = f'mean_{key}'
        std_key = f'std_{key}'
        if mean_key in stats_data and std_key in stats_data:
            logging.info(f"{key}: {stats_data[mean_key]:.4f} ± {stats_data[std_key]:.4f}")

    # 返回结果
    return {
        'fold_metrics': fold_metrics_list,
        'stats_data': stats_data,
        'overall_metrics': overall_metrics,
        'complexity_info': fold_complexity_info,
        'roc_save_path': roc_save_path,
        'execute_time': execute_time,
        'all_fold_data': all_fold_data
    }




# ===== 主入口 =====
if __name__ == '__main__':
    # 设置随机种子
    random_seed = 42
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    base_dir = r"D:\DATASET\CMDC12G\Spectro_CNN_feature"
    run_five_fold(base_dir, random_seed=random_seed)