import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import os

class SecurityMetrics:
    def __init__(self):
        self.scores_genuine = []
        self.scores_imposter = []
        os.makedirs("metrics", exist_ok=True)

    def add_genuine_score(self, score):
        """Добавить оценку для легитимного доступа"""
        self.scores_genuine.append(score)

    def add_imposter_score(self, score):
        """Добавить оценку для нелегитимного доступа"""
        self.scores_imposter.append(score)

    def calculate_eer(self):
        """Рассчитать EER (Equal Error Rate)"""
        if not self.scores_genuine or not self.scores_imposter:
            return None, None

        y_true = [1] * len(self.scores_genuine) + [0] * len(self.scores_imposter)
        y_scores = self.scores_genuine + self.scores_imposter

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        fnr = 1 - tpr

        eer_index = np.nanargmin(np.abs(fpr - fnr))
        eer = fpr[eer_index]
        eer_threshold = thresholds[eer_index]

        return eer, eer_threshold

    def calculate_far_frr_at_threshold(self, threshold):
        """Рассчитать FAR и FRR при заданном пороге"""
        if not self.scores_genuine or not self.scores_imposter:
            return None, None

        frr = sum(1 for s in self.scores_genuine if s < threshold) / len(self.scores_genuine)
        far = sum(1 for s in self.scores_imposter if s >= threshold) / len(self.scores_imposter)

        return far, frr

    def plot_roc_curve(self, filename="metrics/roc_curve.png"):
        """Построить ROC-кривую"""
        if not self.scores_genuine or not self.scores_imposter:
            return

        y_true = [1] * len(self.scores_genuine) + [0] * len(self.scores_imposter)
        y_scores = self.scores_genuine + self.scores_imposter

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FAR)')
        plt.ylabel('True Positive Rate (1 - FRR)')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        plt.savefig(filename)
        plt.close()
        print(f"✅ ROC-кривая сохранена в {filename}")