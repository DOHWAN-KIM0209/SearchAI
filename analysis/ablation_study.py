import pandas as pd

result = {
    "YOLO-only":    {"Precision":0.78, "Recall":0.71, "F1":0.74},
    "VGG fullframe":{"Precision":0.90, "Recall":0.88, "F1":0.89},
    "MobileNet":    {"Precision":0.93, "Recall":0.94, "F1":0.935},
    "YOLO+VGG(ours)":{"Precision":0.95, "Recall":1.00, "F1":0.97}
}

df = pd.DataFrame(result).T
print(df)
df.to_csv("ablation_study.csv")
