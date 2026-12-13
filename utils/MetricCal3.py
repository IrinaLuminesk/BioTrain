import torch
import torch.nn.functional as F

import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    recall_score,
    f1_score,
    precision_score,
    roc_curve
)
#Dành riêng cho ArcFace
class MetricCal3():
    def __init__(self, device, pair_type=None, similar_type=1, threshold=None):
        self.device = device
        self.pair_type = pair_type
        self.similar_type = similar_type
        self.threshold = threshold

        self.reset()
    def reset(self):
        self.y_true = []
        self.y_preds = []
        self.y_distance = []

        self.eer = None
        self.eer_threshold = None

        self.loss = torch.zeros(1, device=self.device)
        self.total_batch_size = torch.zeros(
            1, device=self.device
        )
    
    #Khoảng cách d của Contrastive loss và triplet loss có thể sử dụng cosine hoặc eucliden
    @torch.no_grad()
    def calculate_distance(self, embs1, embs2):

        match self.similar_type:

            case 1:  # Euclidean
                distance = F.pairwise_distance(
                    embs1, embs2, p=2
                )

            case 2:  # Cosine
                similarity = F.cosine_similarity(
                    embs1, embs2, dim=1
                )
                distance = 1 - similarity

            case _:
                raise ValueError(
                    f"Invalid similar_type: {self.similar_type}"
                )

        return distance
    @torch.no_grad()
    #Dùng cho test vì test sẽ trả về embedding của 2 hoặc 3 ảnh
    def update_test(self, loss, embs1, embs2, embs3=None, labels=None):
        batch_size = embs1.size(0)

        self.loss += loss.detach() * batch_size
        self.total_batch_size += batch_size

        match self.pair_type:

            case 1:  # Contrastive Loss

                distance = self.calculate_distance(
                    embs1, embs2
                )

                self.y_true.extend(
                    labels.detach().cpu().tolist()
                )

                self.y_distance.extend(
                    distance.detach().cpu().tolist()
                )

            case 2:  # Triplet Loss

                if embs3 is None:
                    raise ValueError(
                        "Triplet Loss requires embs3"
                    )

                positive_distance = self.calculate_distance(
                    embs1, embs2
                )

                negative_distance = self.calculate_distance(
                    embs1, embs3
                )

                self.y_true.extend([0] * batch_size)
                self.y_true.extend([1] * batch_size)

                self.y_distance.extend(
                    positive_distance.detach().cpu().tolist()
                )

                self.y_distance.extend(
                    negative_distance.detach().cpu().tolist()
                )

            case _:
                raise ValueError(
                    f"Invalid pair_type: {self.pair_type}"
                )

    def update_train(self, loss, logits, labels):
        batch_size = labels.size(0)

        self.loss += loss.detach() * batch_size
        self.total_batch_size += batch_size

        self.y_true.extend(
            labels.detach().cpu().tolist()
        )
        predictions = logits.argmax(dim=1)
        self.y_preds.extend(
            predictions.detach().cpu().tolist()
        )

    def get_threshold(self):

        y_true = np.asarray(self.y_true)
        distances = np.asarray(self.y_distance)

        fpr, tpr, thresholds = roc_curve(
            y_true,
            distances,
            pos_label=1,
            drop_intermediate=False
        )

        fnr = 1 - tpr

        eer_index = np.nanargmin(
            np.abs(fpr - fnr)
        )

        self.eer = (
            fpr[eer_index] + fnr[eer_index]
        ) / 2

        self.eer_threshold = thresholds[eer_index]

        if self.threshold is not None:
            threshold = self.threshold
        else:
            threshold = self.eer_threshold

        predictions = (
            distances <= threshold
        ).astype(int)

        # Convert predictions to:
        # 0 = Genuine, 1 = Impostor
        self.y_preds = predictions.tolist()

        return self.eer, self.eer_threshold

    def get_tar_at_far(self, target_far=0.01):

        y_true = np.asarray(self.y_true)
        distances = np.asarray(self.y_distance)

        fpr, tpr, thresholds = roc_curve(
            y_true,
            distances,
            pos_label=1,
            drop_intermediate=False
        )

        valid_indices = np.where(
            (fpr <= target_far) &
            np.isfinite(thresholds)
        )[0]

        if len(valid_indices) == 0:
            return 0.0, -np.inf

        best_idx = valid_indices[
            np.argmax(tpr[valid_indices])
        ]

        tar = tpr[best_idx]
        distance_threshold = thresholds[best_idx]

        return tar, distance_threshold

    @property
    def avg_loss(self):
        return (
            (self.loss / self.total_batch_size).item()
            if self.total_batch_size > 0 else 0.0
        )

    @property
    def ROC_AUC(self):

        return roc_auc_score(
            self.y_true,
            self.y_distance,
            average="macro"
        )

    @property
    def Accuracy_score(self):
        return accuracy_score(
            y_true=self.y_true,
            y_pred=self.y_preds
        )

    @property
    def Precision_score(self):
        return precision_score(
            y_true=self.y_true,
            y_pred=self.y_preds,
            average="macro",
            zero_division=0
        )

    @property
    def Recall_score(self):
        return recall_score(
            y_true=self.y_true,
            y_pred=self.y_preds,
            average="macro",
            zero_division=0
        )

    @property
    def F1_score(self):
        return f1_score(
            y_true=self.y_true,
            y_pred=self.y_preds,
            average="macro",
            zero_division=0
        )

    @property
    def FAR(self):

        y_true = np.asarray(self.y_true)
        y_pred = np.asarray(self.y_preds)

        negative_pairs = y_true == 1

        if negative_pairs.sum() == 0:
            return 0.0

        return np.mean(
            y_pred[negative_pairs] == 0
        )

    @property
    def FRR(self):

        y_true = np.asarray(self.y_true)
        y_pred = np.asarray(self.y_preds)

        positive_pairs = y_true == 0

        if positive_pairs.sum() == 0:
            return 0.0

        return np.mean(
            y_pred[positive_pairs] == 1
        )

    @property
    def TAR(self):
        y_true = np.asarray(self.y_true)
        y_pred = np.asarray(self.y_preds)

        positive_pairs = y_true == 0

        if positive_pairs.sum() == 0:
            return 0.0

        return np.mean(
            y_pred[positive_pairs] == 0
        )

