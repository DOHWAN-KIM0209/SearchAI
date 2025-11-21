import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = np.arange(0.1, 1.0, 0.05)
prec_list, rec_list, f1_list = [], [], []

for t in thresholds:
    preds = (y_prob > t).astype(int)
    prec_list.append(precision_score(y_true, preds))
    rec_list.append(recall_score(y_true, preds))
    f1_list.append(f1_score(y_true, preds))

plt.plot(thresholds, f1_list)
plt.savefig("threshold_sensitivity.png")
