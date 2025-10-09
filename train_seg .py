from ultralytics import YOLO

# 将你的主执行代码放入一个函数中，例如 main()
def run_training():

    # 开始训练
    # print("开始使用 coco8-seg 数据集进行训练...")
   # 加载一个预训练的分割模型 (例如 nano 版)
    model = YOLO('yolo11s-seg.pt')

# 开始训练，YOLOv8 会自动下载并使用 coco8-seg 数据集
# print("开始使用 coco8-seg 数据集进行训练...")
    results = model.train(
        data=r"E:\datasets\2022年山西农谷番茄小镇温室串番茄果实数据集\数据集\果梗标注提取10.9\data\data.yaml",  # 直接指定数据集名称
        epochs=300,             # 训练10个轮次就足够测试了
        imgsz=640,
        batch= 32 ,           # 批次大小设小一点
        project='runs/segment',   # 主文件夹
        name='yolo11s-seg-1004张'
    )

    print("训练完成！流程已成功跑通。")
    print(f"结果保存在: {results.save_dir}")

# 这是脚本的主入口
if __name__ == '__main__':
    # 只有在直接运行此 .py 文件时，下面这行代码才会被执行
    run_training()