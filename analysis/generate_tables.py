import pandas as pd

data = {
    "Model": ["YOLO-only", "MobileNet", "VGG FullFrame", "ROI VGG", "YOLO+VGG"],
    "Precision": [p1, p2, p3, p4, p5],
    "Recall":    [r1, r2, r3, r4, r5],
    "F1":        [f1, f2, f3, f4, f5],
}
df = pd.DataFrame(data)
df.to_csv("analysis_result/table_results.csv", index=False)
