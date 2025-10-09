import pandas as pd
import matplotlib.pyplot as plt
import os

csv_path = r'e:\code\番茄\ultralytics\runs\detect\raw-mature-stem-yolo11\results.csv'
df = pd.read_csv(csv_path)

metrics = [
    'train/box_loss', 'train/cls_loss', 'train/dfl_loss',
    'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
    'val/box_loss', 'val/cls_loss', 'val/dfl_loss'
]

output_dir = r'e:\code\番茄\ultralytics\runs\detect\raw-mature-stem-yolo11\plots'
os.makedirs(output_dir, exist_ok=True)

for metric in metrics:
    if metric in df.columns:
        plt.figure()
        plt.plot(df[metric], label=metric)
        plt.xlabel('Epoch')
        plt.ylabel('Value')
        plt.title(metric)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        save_path = os.path.join(output_dir, f'{metric.replace("/", "_")}.png')
        plt.savefig(save_path)
        plt.close()
        print(f'已保存: {save_path}')