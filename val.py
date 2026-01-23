from ultralytics import YOLO


def main():
    model = YOLO("runs/segment/510张stem/weights/best.pt")
    result = model.val(
        data=r"E:\datasets\2022年山西农谷番茄小镇温室串番茄果实数据集\数据集\果梗标注提取\data\data.yaml"
    )
    print("评估结果:")
    # 兼容 SegmentMetrics 对象
    if hasattr(result, "results_dict"):
        for k, v in result.results_dict.items():
            print(f"{k}: {v:.4f}")
    else:
        print(result)


if __name__ == "__main__":
    main()
