from sklearn.metrics import roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt
import numpy as np

y_true = all_labels
y_prob = all_probs  # softmax[:,1] 저장한 값

fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)

precision, recall, _ = precision_recall_curve(y_true, y_prob)

plt.figure()
plt.plot(fpr, tpr)
plt.savefig("roc_curve.png")

plt.figure()
plt.plot(recall, precision)
plt.savefig("pr_curve.png")
