import os
import json
import torch
import logging
import numpy as np
import torch.nn as nn
import torchvision.transforms as transforms
from datetime import datetime
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    roc_auc_score
from pathlib import Path
from CustomDataset import CustomDataset
from ImageModel import ImageModel
from NumModel import NumModel
from FusionModel import FusionModel
from VisualExperiment import save_roc_arrays, model_complexity_simple, printResult
import copy

# ========== 日志设置 ==========
execute_time = datetime.now().strftime('%Y_%m_%d_%H_%M')
log_dir = f'D:/project/ABAFnet-main/experiments/log/{execute_time}'
os.makedirs(log_dir, exist_ok=True)
log_name = os.path.join(log_dir, f'log_{execute_time}.txt')
logging.basicConfig(filename=log_name, level=logging.INFO)

# ========== TensorBoard 设置 ==========
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir=log_dir)

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
DATASET_DIR = PROJECT_ROOT / "DATASET"
THOP_AVAILABLE = True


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


def summarize_five_fold(acc_list, pos_metrics, neg_metrics, auc_list=None):
    acc_mean = np.mean(acc_list)
    pos_mean = np.mean(pos_metrics, axis=0)
    neg_mean = np.mean(neg_metrics, axis=0)

    print("\n===== 📊 Average Metrics Across 5 Folds =====")
    print(f"Overall Accuracy: {acc_mean:.3f} ± {np.std(acc_list):.3f}")

    if auc_list is not None:
        auc_mean = np.mean(auc_list)
        print(f"Average AUC-ROC: {auc_mean:.3f} ± {np.std(auc_list):.3f}")
        print(f"Individual AUCs: {[round(a, 3) for a in auc_list]}")

    print(f"D  ACC={acc_mean:.3f}, PRE={pos_mean[0]:.3f}, REC={pos_mean[1]:.3f}, F1={pos_mean[2]:.3f}")
    print(f"ND ACC={acc_mean:.3f}, PRE={neg_mean[0]:.3f}, REC={neg_mean[1]:.3f}, F1={neg_mean[2]:.3f}")

    logging.info("\n=====  Average Metrics Across 5 Folds =====")
    logging.info(f"Overall Accuracy: {acc_mean:.3f} ± {np.std(acc_list):.3f}")
    if auc_list is not None:
        logging.info(f"Average AUC-ROC: {auc_mean:.3f} ± {np.std(auc_list):.3f}")
    logging.info(f"Depressed    → PRE={pos_mean[0]:.3f}, REC={pos_mean[1]:.3f}, F1={pos_mean[2]:.3f}")
    logging.info(f"Non-Depressed→ PRE={neg_mean[0]:.3f}, REC={neg_mean[1]:.3f}, F1={neg_mean[2]:.3f}")


def valid_fusion_with_scores(model, device, data_loader):
    model.eval()
    all_predicted, all_targets, all_scores = [], [], []

    with torch.no_grad():
        for img1, img2, img3, num_features, labels in data_loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            img3 = img3.to(device)
            num_features = num_features.to(device)

            logits = model(img1, img2, img3, num_features).view(-1)  # (B,)
            prob_pos = torch.sigmoid(logits)  # (B,) 正类概率
            preds = (prob_pos > 0.5).int()

            all_predicted.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().int().numpy())
            all_scores.extend(prob_pos.cpu().numpy())

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_predicted, dtype=np.int64)
    y_score = np.asarray(all_scores, dtype=np.float32)
    return y_true, y_pred, y_score


def calculate_metrics(y_true, y_pred, y_score):
    """计算所有指标"""
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    auc_score = roc_auc_score(y_true, y_score)

    # 计算正类和负类的指标
    pos_metrics = [precision[1], recall[1], f1[1]] if len(precision) > 1 else [0, 0, 0]
    neg_metrics = [precision[0], recall[0], f1[0]] if len(precision) > 0 else [0, 0, 0]

    return acc, pos_metrics, neg_metrics, auc_score


def trainzaoting_fusion(model, device, epochs, train_loader, valid_loader, criterion, optimizer, modelname):
    assert epochs == 200
    for epoch in range(epochs):
        print(f'Epoch {epoch + 1}/{epochs}')
        model.train()
        all_predicted, all_targets = [], []

        for img1, img2, img3, num_features, labels in train_loader:
            img1, img2, img3, num_features, labels = img1.to(device), img2.to(device), img3.to(device), num_features.to(
                device), labels.to(device).float()
            optimizer.zero_grad()
            outputs = model(img1, img2, img3, num_features).view(-1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            preds = (torch.sigmoid(outputs) > 0.5).int().cpu().numpy()
            all_predicted.extend(preds)
            all_targets.extend(labels.cpu().int().numpy())

    os.makedirs(os.path.dirname(modelname), exist_ok=True)
    torch.save(model.state_dict(), modelname)

def build_dataset_by_fold(fold_name, split, config, transform):
    import os
    import pandas as pd

    csv_file_path = os.path.join(config['csv_file'], f"{fold_name}_{split}_emolarge_features.csv")
    df = pd.read_csv(csv_file_path)

    img_dir1 = os.path.join(config['envelope_path'], fold_name, split)
    img_dir2 = os.path.join(config['spec_path'], fold_name, split)
    img_dir3 = os.path.join(config['mel_path'], fold_name, split)

    data_list_img1, data_list_img2, data_list_img3, data_list_num, label_list = [], [], [], [], []

    for file in os.listdir(img_dir3):
        p1 = os.path.join(img_dir1, file)
        p2 = os.path.join(img_dir2, file)
        p3 = os.path.join(img_dir3, file)
        label = int(os.path.splitext(file)[0].split('_')[2])

        name_no_ext = os.path.splitext(file)[0]
        row = df[df['name'] == name_no_ext]
        if row.empty:
            raise ValueError(f"Feature not found for {name_no_ext} in {csv_file_path}")

        data_list_img1.append(p1)
        data_list_img2.append(p2)
        data_list_img3.append(p3)
        data_list_num.append(row.drop(columns=['name']).values.tolist()[0])
        label_list.append(label)

    return CustomDataset(data_list_img1, data_list_img2, data_list_img3, data_list_num, label_list, transform)


def train_main_fusion(config: dict, fold_name, random_seed=99):
    """训练并测试一个折，返回测试结果和指标"""
    logging.info(f'Processing fold: {fold_name}, random_seed: {random_seed}')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_set = build_dataset_by_fold(fold_name, "train", config, transform)
    test_set = build_dataset_by_fold(fold_name, "test", config, transform)

    train_loader = DataLoader(train_set, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_set, batch_size=config['batch_size'], shuffle=False)

    _, _, _, input_size_num = train_set.feature_size()
    img_model = ImageModel(nn.ReLU())
    num_model = NumModel(input_size_num)
    model = FusionModel(img_model, num_model, num_heads=8).to(device)

    # ============= 计算模型复杂度 =============
    complexity_info = None
    if THOP_AVAILABLE:
        try:
            img1_b, img2_b, img3_b, num_b, _ = next(iter(train_loader))
            img1_b = img1_b.to(device)
            img2_b = img2_b.to(device)
            img3_b = img3_b.to(device)
            num_b = num_b.to(device)
            sample_input = (img1_b, img2_b, img3_b, num_b)

            model_for_profile = copy.deepcopy(model).to(device)
            complexity_info = model_complexity_simple(
                model_for_profile,
                sample_input,
                device=device
            )
            del model_for_profile
        except Exception as e:
            print(f"复杂度计算失败: {e}")
            complexity_info = None

    MODEL_DIR = PROJECT_ROOT / "model"
    model_path = os.path.join(MODEL_DIR, 'ABAFnet_pth', f"ABAFnet_{fold_name}_epoch200.pth")

    if not os.path.exists(model_path):
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        trainzaoting_fusion(model, device, config['epochs'], train_loader, test_loader, criterion, optimizer,
                            model_path)

    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f">>> Loaded existing model for fold {fold_name}")

    # 测试集进行测试
    all_trues, all_predicted, all_scores = valid_fusion_with_scores(model, device, test_loader)

    # 计算指标
    acc, pos_metrics, neg_metrics, auc_score = calculate_metrics(all_trues, all_predicted, all_scores)

    # 保存单个折的ROC数据
    dataset_name = "CMDC"
    model_tag = f"ABAFnet_CMDC_w0.1_0.2_0.6_0.1_{fold_name}"
    save_dir = os.path.join("roc_cache", dataset_name, execute_time)
    save_roc_arrays(
        save_dir=save_dir,
        model_tag=model_tag,
        split_tag="test",
        y_true=all_trues,
        y_score=all_scores,
        y_pred=all_predicted,
        seed=random_seed
    )

    # 打印单个折的结果
    print(f"\n===== Results for fold {fold_name} =====")
    printResult(all_trues, all_predicted, all_scores, complexity_info, seed=random_seed)

    # 返回指标和数据用于汇总
    return {
        'fold_name': fold_name,
        'acc': acc,
        'pos_metrics': pos_metrics,
        'neg_metrics': neg_metrics,
        'auc': auc_score,
        'data': {
            'y_true': all_trues,
            'y_pred': all_predicted,
            'y_score': all_scores
        },
        'complexity_info': complexity_info
    }


def cross_validate_fusion(config: dict, json_path: str, random_seed=99):
    """执行五折交叉验证并汇总结果"""
    with open(json_path, 'r') as f:
        split_data = json.load(f)

    all_fold_results = []
    all_fold_data = []
    acc_list = []
    pos_metrics_list = []
    neg_metrics_list = []
    auc_list = []

    # 处理每个折
    for fold_name, split in split_data.items():
        print(f"\n{'=' * 60}")
        print(f"Processing fold: {fold_name}")
        print(f"{'=' * 60}")

        fold_result = train_main_fusion(config, fold_name, random_seed)
        all_fold_results.append(fold_result)
        all_fold_data.append(fold_result['data'])

        # 收集指标
        acc_list.append(fold_result['acc'])
        pos_metrics_list.append(fold_result['pos_metrics'])
        neg_metrics_list.append(fold_result['neg_metrics'])
        auc_list.append(fold_result['auc'])

    # ========== 打印各折平均结果 ==========
    print(f"\n{'=' * 60}")
    print("📊 Five-Fold Cross Validation Results")
    print(f"{'=' * 60}")
    summarize_five_fold(acc_list, pos_metrics_list, neg_metrics_list, auc_list)

    # ========== 合并所有折的数据 ==========
    print(f"\n{'=' * 60}")
    print("📦 Merging data from all folds...")

    # 合并数据
    all_y_true = np.concatenate([d['y_true'] for d in all_fold_data])
    all_y_pred = np.concatenate([d['y_pred'] for d in all_fold_data])
    all_y_score = np.concatenate([d['y_score'] for d in all_fold_data])

    # 计算总体指标
    overall_acc, overall_pos, overall_neg, overall_auc = calculate_metrics(
        all_y_true, all_y_pred, all_y_score
    )

    # ========== 打印合并后总体结果 ==========
    print(f"\n{'=' * 60}")
    print("📊 Overall Results (All folds combined)")
    print(f"{'=' * 60}")

    # 获取第一个折的复杂度信息（所有折相同）
    fold_complexity_info = all_fold_results[0]['complexity_info'] if all_fold_results else None

    # 使用printResult打印总体结果
    printResult(all_y_true, all_y_pred, all_y_score, fold_complexity_info, seed=random_seed)

    # ========== 保存合并数据 ==========
    dataset_name = "CMDC"
    save_dir = os.path.join("roc_cache", dataset_name, execute_time)
    merged_model_tag = "ABAFnet_CMDC_5fold_merged"

    save_roc_arrays(
        save_dir=save_dir,
        model_tag=merged_model_tag,
        split_tag="overall",
        y_true=all_y_true,
        y_score=all_y_score,
        y_pred=all_y_pred,
        seed=random_seed
    )

    # ========== 保存统计结果 ==========
    stats_data = {
        # 各折指标列表
        'fold_accuracies': np.array(acc_list, dtype=np.float32),
        'fold_aucs': np.array(auc_list, dtype=np.float32),
        'fold_pos_precisions': np.array([pm[0] for pm in pos_metrics_list], dtype=np.float32),
        'fold_pos_recalls': np.array([pm[1] for pm in pos_metrics_list], dtype=np.float32),
        'fold_pos_f1s': np.array([pm[2] for pm in pos_metrics_list], dtype=np.float32),
        'fold_neg_precisions': np.array([nm[0] for nm in neg_metrics_list], dtype=np.float32),
        'fold_neg_recalls': np.array([nm[1] for nm in neg_metrics_list], dtype=np.float32),
        'fold_neg_f1s': np.array([nm[2] for nm in neg_metrics_list], dtype=np.float32),

        # 平均指标
        'mean_accuracy': np.float32(np.mean(acc_list)),
        'std_accuracy': np.float32(np.std(acc_list)),
        'mean_auc': np.float32(np.mean(auc_list)),
        'std_auc': np.float32(np.std(auc_list)),

        # 总体指标
        'overall_accuracy': np.float32(overall_acc),
        'overall_auc': np.float32(overall_auc),
        'overall_pos_precision': np.float32(overall_pos[0]),
        'overall_pos_recall': np.float32(overall_pos[1]),
        'overall_pos_f1': np.float32(overall_pos[2]),
        'overall_neg_precision': np.float32(overall_neg[0]),
        'overall_neg_recall': np.float32(overall_neg[1]),
        'overall_neg_f1': np.float32(overall_neg[2]),

        # 元数据
        'random_seed': random_seed,
        'execute_time': execute_time,
        'model_name': 'ABAFnet',
        'dataset': 'CMDC',
        'n_folds': len(all_fold_results)
    }

    # 保存统计文件
    stats_path = os.path.join(save_dir, f"ABAFnet_CMDC_5fold_stats_seed{random_seed}.npz")
    np.savez_compressed(stats_path, **stats_data)
    print(f">>> Statistics saved: {stats_path}")

    # 记录日志
    logging.info(f"\n{'=' * 60}")
    logging.info("Five-Fold Cross Validation Results Summary")
    logging.info(f"{'=' * 60}")
    logging.info(f"Mean Accuracy: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
    logging.info(f"Mean AUC: {np.mean(auc_list):.4f} ± {np.std(auc_list):.4f}")
    logging.info(f"Overall Accuracy: {overall_acc:.4f}")
    logging.info(f"Overall AUC: {overall_auc:.4f}")
    logging.info(f"Depressed (Overall) → PRE={overall_pos[0]:.3f}, REC={overall_pos[1]:.3f}, F1={overall_pos[2]:.3f}")
    logging.info(
        f"Non-Depressed (Overall) → PRE={overall_neg[0]:.3f}, REC={overall_neg[1]:.3f}, F1={overall_neg[2]:.3f}")

    return all_fold_results, stats_data


if __name__ == '__main__':
    config1 = {
        "mel_path": str(DATASET_DIR / "CMDC12G" / "mel_spectrogram"),
        "spec_path": str(DATASET_DIR / "CMDC12G" / "spectrogram"),
        "envelope_path": str(DATASET_DIR / "CMDC12G" / "envelope"),
        "csv_file": str(DATASET_DIR / "CMDC12G" / "emolarge_features"),
        "batch_size": 32,
        'learning_rate': 0.001,
        'epochs': 200
    }
    json_path = str(DATASET_DIR / "CMDC12G" / "cmdc_five_fold_infofile.json")

    # 执行五折交叉验证
    all_results, stats = cross_validate_fusion(config1, json_path, random_seed=99)

    print(f"\n{'=' * 60}")
    print("✅ Five-fold cross validation completed!")
    print(f"Results saved in: roc_cache/CMDC/{execute_time}")
    print(f"{'=' * 60}")