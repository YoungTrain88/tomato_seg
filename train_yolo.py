# from ultralytics import YOLO

# # 加载一个预训练的分割模型 (例如 nano 版)
# model = YOLO('yolov8n-seg.pt')

# # 开始训练，YOLOv8 会自动下载并使用 coco8-seg 数据集
# # print("开始使用 coco8-seg 数据集进行训练...")
# results = model.train(
#     data='coco8-seg.yaml',  # 直接指定数据集名称
#     epochs=10,             # 训练10个轮次就足够测试了
#     imgsz=640,
#     batch=4                # 批次大小设小一点
# )

# # print("训练完成！流程已成功跑通。")


from ultralytics import YOLO

# 将你的主执行代码放入一个函数中，例如 main()
def run_training():
    # 加载一个预训练的分割模型 (例如 nano 版)
    model = YOLO('yolo11n.pt')

    # 开始训练
    # print("开始使用 coco8-seg 数据集进行训练...")
    results = model.train(
        data=r"E:\datasets\2022年山西农谷番茄小镇温室串番茄果实数据集\数据集\tomato\data\data.yaml",  # 直接指定数据集名称
        epochs=250,             # 训练10个轮次就足够测试了
        imgsz=640,
        batch=32,
        name='raw-mature-stem-yolo11-2'   # 建议给任务起个名字，方便区分
    )
    print("训练完成！流程已成功跑通。")
    print(f"结果保存在: {results.save_dir}")

# 这是脚本的主入口
if __name__ == '__main__':
    # 只有在直接运行此 .py 文件时，下面这行代码才会被执行
    run_training()