#Dùng để train Arcface

import argparse
import random
import numpy as np
from tqdm import tqdm
from learning_rate_helper.learning_rate import PiecewiseScheduler, WarmupCosineScheduler
from model_builder.baseline_model2 import Model
from dataset_helper.DatasetLoader2 import DatasetLoader as ArcFaceDatasetLoader
from dataset_helper.DatasetLoader import DatasetLoader as PairDatasetLoader
from loss_helper.LossFunction import LossFunction
from utils.MetricCal3 import MetricCal3 
from utils.Utilities import Get_Min_EER, Loading_Checkpoint, Saving_Best, Saving_Checkpoint, Saving_Metric3, YAML_Reader, get_valid_far_targets

import torch
import torch.optim as optim
from torch import nn

def parse_args():
    parser = argparse.ArgumentParser(description="A simple argparse example")
    
    # Add arguments
    parser.add_argument(
    "--cfg",
    type=str,
    default="config/default_config2.yaml",
    help="Config file used to train the model (default: config/default_config.yaml)"
    )
    args = parser.parse_args()
    config = YAML_Reader(args.cfg)
    return config


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(epoch: int, end_epoch: int, model, loader, criterion, optimizer, device):
    model.train()
    metrics = MetricCal3(device=device)
    for images, labels in tqdm(loader, total=len(loader), desc="Training epoch [{0}/{1}]".
                                format(epoch, end_epoch)):
        optimizer.zero_grad()
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _ = model(images, labels)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        metrics.update_train(loss=loss, logits=logits, labels=labels)
    return metrics

def validate(epoch, end_epoch, model, pair_type, similar_type, loader, criterion, device):
    model.eval()
    metrics = MetricCal3(device=device, pair_type=pair_type, similar_type=similar_type)
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), desc="Validating epoch [{0}/{1}]".
                                format(epoch, end_epoch)):
            match pair_type:
                case 1:
                    imgs1, imgs2, labels = batch
                    imgs1, imgs2 = imgs1.to(device, non_blocking=True), imgs2.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    embs1, embs2 = model(imgs1), model(imgs2)
                    loss = criterion(embs1=embs1, embs2=embs2, labels=labels)
                    metrics.update_test(loss=loss, embs1=embs1, embs2=embs2, labels=labels)
                case 2:
                    anchor_imgs, positive_imgs, negative_imgs = batch
                    anchor_imgs = anchor_imgs.to(device, non_blocking=True)
                    positive_imgs, negative_imgs = positive_imgs.to(device, non_blocking=True), negative_imgs.to(device, non_blocking=True)
                    embs1, embs2, embs3 = model(anchor_imgs), model(positive_imgs), model(negative_imgs)
                    loss = criterion(embs1=embs1, embs2=embs2, embs3=embs3)
                    metrics.update_test(loss=loss, embs1=embs1, embs2=embs2, embs3=embs3)
                case _:
                    raise ValueError(
                    f"Invalid pair_type: {pair_type}. Expected 1 or 2.")
    return metrics

def get_negative_pair_number(sample, pair_type):
    match(pair_type):
        case 1: #Contrastive Loss
            return sample / 2
        case 2:
            return sample

def main():
    config = parse_args()
    set_seed()

    #Data parameters
    # root_path = config["DATASET"]["ROOT_FOLDER"]
    train_path = config["DATASET"]["TRAIN_FOLDER"]
    # train_sample = int(config["DATASET"]["TRAIN_SAMPLE"])
    val_path = config["DATASET"]["VAL_FOLDER"]
    val_sample = int(config["DATASET"]["VAL_SAMPLE"])
    mean = config["TRAIN"]["DATA"]["MEAN"]
    std = config["TRAIN"]["DATA"]["STD"]
    batch_size = config["TRAIN"]["DATA"]["BATCH_SIZE"]
    

    #Training parameters
    img_size = config["TRAIN"]["DATA"]["IMAGE_SIZE"]
    pair_type = int(config["TRAIN"]["DATA"]["PAIR_TYPE"])
    similar_type = int(config["TRAIN"]["DATA"]["SIMILAR_TYPE"])
    margin = float(config["TRAIN"]["DATA"]["MARGIN"])
    enabled_transform = config["TRAIN"]["TRANSFORM"]
    begin_epoch = config["TRAIN"]["TRAIN_PARA"]["BEGIN_EPOCH"] 
    end_epoch = config["TRAIN"]["TRAIN_PARA"]["END_EPOCH"]
    resume = config["TRAIN"]["TRAIN_PARA"]["RESUME"]
    early_stopping = int(config["TRAIN"]["TRAIN_PARA"]["EARLY_STOPPING"])
    patience = config["TRAIN"]["TRAIN_PARA"]["PATIENCE"]
    epochs_no_improve = 0
    model_type = int(config["TRAIN"]["TRAIN_PARA"]["MODEL_TYPE"])
    embedding_dim = int(config["TRAIN"]["TRAIN_PARA"]["EMBEDDING_DIM"])
    head_type = int(config["TRAIN"]["TRAIN_PARA"]["HEAD_TYPE"])

    #Learning_rate
    learning_rate_type = int(config["TRAIN"]["TRAIN_PARA"]["LEARNING_RATE_TYPE"])
    learning_rate_para = None
    match learning_rate_type:
        case 1:
            learning_rate_para = config["TRAIN"]["LEARNING_RATE"]["PieceWise"]
            lr_schedule = PiecewiseScheduler(
                start_lr=learning_rate_para["START_LR"],
                max_lr=learning_rate_para["MAX_LR"],
                min_lr=learning_rate_para["MIN_LR"],
                rampup_epochs=learning_rate_para["RAMPUP_EPOCHS"],
                sustain_epochs=learning_rate_para["SUSTAIN_EPOCHS"],
                exp_decay=learning_rate_para["EXP_DECAY"]
            )
            print("Training using PiecewiseScheduler")
        case 2:
            learning_rate_para = config["TRAIN"]["LEARNING_RATE"]["WarmupCosine"]
            lr_schedule = WarmupCosineScheduler(
                start_lr=learning_rate_para["START_LR"],
                max_lr=learning_rate_para["MAX_LR"],
                min_lr=learning_rate_para["MIN_LR"],
                rampup_epochs=learning_rate_para["RAMPUP_EPOCHS"],
                sustain_epochs=learning_rate_para["SUSTAIN_EPOCHS"],
                total_epochs=end_epoch
            )
            print("Training using WarmupCosineScheduler")
        case _:
            raise ValueError("Not valid learning rate")

    #Optional
    save_checkpoint = config["TRAIN"]["OPTIONAL"]["SAVE_CHECKPOINT"]
    save_best = config["TRAIN"]["OPTIONAL"]["SAVE_BEST"]
    save_metrics = config["TRAIN"]["OPTIONAL"]["SAVE_METRICS"]
    checkpoint_path = config["TRAIN"]["OPTIONAL"]["CHECKPOINT_PATH"]
    best_path = config["TRAIN"]["OPTIONAL"]["BEST_PATH"]
    metrics_path = config["TRAIN"]["OPTIONAL"]["METRICS_PATH"]
    tar_at_fars = config["TRAIN"]["OPTIONAL"]["TAR_AT_FAR"] #Danh sách các chỉ số FAR
    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_data = ArcFaceDatasetLoader(
        path=train_path,
        batch_size=batch_size,
        std=std,
        mean=mean,
        img_size=img_size,
        enable_transform=enabled_transform)
    training_loader = train_data.dataset_loader()
    num_classes = train_data.num_classes()

    val_data = PairDatasetLoader(
        path=val_path,
        pair_type=pair_type,
        batch_size=batch_size,
        number_of_sample=val_sample,
        std=std,
        mean=mean,
        img_size=img_size,
        enable_transform=False)
    val_loader = val_data.dataset_loader("val")
    val_negative_pair = get_negative_pair_number(val_sample, pair_type)
    
    model = Model(model_type=model_type, embedding_dim=embedding_dim, head_type=head_type, num_classes=num_classes).to(device)

    val_criterion = LossFunction(pair_type=pair_type, margin=margin, similar_type=similar_type)
    train_criterion = nn.CrossEntropyLoss()


    optimizer = optim.AdamW(model.parameters(), lr=learning_rate_para["MAX_LR"], weight_decay=1e-2)


    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_schedule)
    best_eer = 999999999999

    if resume == True:
        begin_epoch = Loading_Checkpoint(path=checkpoint_path,
                                         model=model,
                                         optimizer=optimizer,
                                         scheduler=scheduler,
                                         device=device)
        best_eer = Get_Min_EER(metrics_path)
    for epoch in range(begin_epoch, end_epoch):
        train_metrics = train(epoch, 
                                end_epoch,
                                model=model,
                                loader=training_loader, 
                                criterion=train_criterion, 
                                optimizer=optimizer, 
                                device=device)
        train_loss, train_accuracy = train_metrics.avg_loss, train_metrics.Accuracy_score
        train_metric_values = {
            "train_loss": train_loss,
            "train_acc": train_accuracy,
            "train_pre": train_metrics.Precision_score,
            "train_rec": train_metrics.Recall_score,
            "train_f1": train_metrics.F1_score,
        }
        scheduler.step()
        print()
        
        val_metrics = validate(epoch, 
                               end_epoch, 
                               model=model, 
                               pair_type=pair_type, 
                               similar_type=similar_type,
                               loader=val_loader, 
                               criterion=val_criterion, 
                               device=device)
        val_EER, val_EER_threshold = val_metrics.get_threshold()
        val_loss = val_metrics.avg_loss
        val_far_threshold = get_valid_far_targets(num_negative_pairs=val_negative_pair, far_targets=tar_at_fars)
        val_tar_metrics = {}
        for far in val_far_threshold:
            tar, threshold = val_metrics.get_tar_at_far(far)
            far_name = f"{far * 100:g}"
            val_tar_metrics[f"v_tar_{far_name}"] = tar
            val_tar_metrics[f"v_tar_{far_name}_threshold"] = threshold
        val_metric_values = {
            "val_loss": val_loss,
            "val_EER": val_EER,
            "val_EER_threshold": val_EER_threshold,
            "val_acc": val_metrics.Accuracy_score,
            "val_pre": val_metrics.Precision_score,
            "val_rec": val_metrics.Recall_score,
            "val_f1": val_metrics.F1_score,
            "val_ROC_AUC": val_metrics.ROC_AUC,
            **val_tar_metrics
        }
        print()

        if save_checkpoint == True:
            Saving_Checkpoint(epoch=epoch, 
                            model=model, 
                            optimizer=optimizer, 
                            scheduler=scheduler,
                            last_epoch=epoch, 
                            path=checkpoint_path)

        print("Epoch [{0}/{1}]: Training loss: {2}, Training Acc: {3}".
            format(epoch, end_epoch, train_loss, train_accuracy))
        print("Epoch [{0}/{1}]: Validation loss: {2}, EER: {3}".
            format(epoch, end_epoch, val_loss, val_EER))
        if val_EER < best_eer:
            if save_best == True:
                print("Validation EER improve from {0} to {1} at epoch {2}. Saving best result".
                    format(round(best_eer, 4), round(val_EER, 4),  epoch))
                Saving_Best(model, best_path)
            else:
                print("Validation accuracy improve from {0} to {1} at epoch {2}".
                    format(round(best_eer, 4), round(val_EER, 4),  epoch))
            best_eer = val_EER
            epochs_no_improve = 0  # reset patience
        else:
            epochs_no_improve += 1
        if save_metrics:
            Saving_Metric3(epoch=epoch, 
                           path=metrics_path,
                           **train_metric_values,
                           **val_metric_values
                        )
        if epochs_no_improve >= patience and early_stopping == True:
            print("Early stopping triggered at epoch {0}".format(epoch))
            break
        print()

    
if __name__ == '__main__':
    main()