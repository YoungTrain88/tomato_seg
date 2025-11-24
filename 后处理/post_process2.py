import math

import cv2
import numpy as np

from ultralytics import YOLO

"""
加入的验证步骤：

几何位置验证：真正的果梗应该紧邻其对应的番茄串的上方。我们可以设定一个严格的距离和位置阈值。

尺寸和形状验证：要采摘的果梗是细长的。如果检测框又宽又大，那它很可能是错误的主藤。我们可以通过宽高比 (Aspect Ratio) 来过滤掉这些错误的检测。

内容特征验证 (高级)：一个真实的果梗框内部，应该包含近似垂直或斜向的、绿色的、线状的像素结构。我们可以通过分析框内图像的特征（例如，使用霍夫直线检测）来判断其内容是否像一个“梗”。
"""


def get_box_center(box):
    """获取边界框的中心点坐标."""
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def validate_stem_content(stem_crop):
    """(高级验证) 检查裁剪出的图像内容是否像一个果梗。 一个简单的实现是检测是否存在明显的、近似垂直的直线。.
    """
    # 转换为灰度图
    gray = cv2.cvtColor(stem_crop, cv2.COLOR_BGR2GRAY)
    # Canny边缘检测
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # 霍夫直线检测
    # minLineLength: 线的最小长度，可以设置为图像高度的一小部分
    # maxLineGap: 线段之间允许的最大间隙
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=10, minLineLength=stem_crop.shape[0] * 0.3, maxLineGap=10)

    if lines is None:
        return False  # 没有检测到任何线

    # 检查是否存在近似垂直的线
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        # 我们寻找垂直线 (90度) 或陡峭的斜线 (例如 60-120 度)
        if 60 < angle < 120:
            return True  # 只要有一条满足条件就认为是有效的

    return False  # 没有找到近似垂直的线


def find_cutting_point_robust(image_path, model, conf_threshold=0.5):
    """一个更稳健的后处理算法，包含了对YOLO检测结果的有效性验证。."""
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"错误: 无法读取图像 {image_path}")
        return None, []

    results = model.predict(original_image, conf=conf_threshold, verbose=False)

    class_names = model.names
    mature_boxes = []
    stem_boxes = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        coords = box.xyxy[0].cpu().numpy().astype(int)

        if class_name == "mature":
            mature_boxes.append(coords)
        elif class_name == "stem":
            stem_boxes.append(coords)

    if not mature_boxes or not stem_boxes:
        print("未同时检测到成熟番茄和果梗。")
        return original_image, []

    vis_image = original_image.copy()
    cutting_points = []

    # 可视化所有原始检测框
    for m_box in mature_boxes:
        cv2.rectangle(vis_image, (m_box[0], m_box[1]), (m_box[2], m_box[3]), (0, 255, 0), 1)
    for s_box in stem_boxes:
        cv2.rectangle(vis_image, (s_box[0], s_box[1]), (s_box[2], s_box[3]), (0, 0, 255), 1)

    for m_box in mature_boxes:
        m_center_x, m_center_y = get_box_center(m_box)
        m_width = m_box[2] - m_box[0]

        best_stem_candidate = None
        min_dist = float("inf")

        # 1. 寻找候选果梗
        for s_box in stem_boxes:
            s_center_x, s_center_y = get_box_center(s_box)

            # --- 有效性验证 (Sanity Checks) ---

            # 验证1: 几何位置验证
            # - 果梗中心必须在番茄中心上方
            # - 果梗底部不能低于番茄顶部太多
            # - 水平中心必须对齐
            is_position_valid = (
                s_center_y < m_center_y
                and s_box[3] > m_box[1] - 20  # 果梗底部在番茄顶部-20像素的下方
                and abs(s_center_x - m_center_x) < m_width * 0.75
            )  # 水平中心偏差小于番茄宽度的75%

            if not is_position_valid:
                continue

            # 验证2: 尺寸和形状验证
            # - 采摘的果梗是细长的，宽高比应该比较大 (高 > 宽)
            s_width = s_box[2] - s_box[0]
            s_height = s_box[3] - s_box[1]
            if s_width == 0 or s_height == 0:
                continue
            aspect_ratio = s_height / s_width
            # - 同时，宽度不能过大（避免选中主藤）
            is_shape_valid = (
                aspect_ratio > 1.2 and s_width < m_width * 0.5
            )  # 高度至少是宽度的1.2倍，且宽度小于番茄宽度的一半

            if not is_shape_valid:
                # 在图上标记被拒绝的stem，方便调试
                cv2.putText(
                    vis_image, "REJECT (SHAPE)", (s_box[0], s_box[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2
                )
                continue

            # 验证3: 内容特征验证 (可选，但效果好)
            stem_crop = original_image[s_box[1] : s_box[3], s_box[0] : s_box[2]]
            if stem_crop.size == 0:
                continue

            is_content_valid = validate_stem_content(stem_crop)
            if not is_content_valid:
                cv2.putText(
                    vis_image, "REJECT (CONTENT)", (s_box[0], s_box[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2
                )
                continue

            # 如果通过所有验证，则计算距离并更新最佳候选
            dist = math.sqrt(
                (m_center_x - s_center_x) ** 2 + (m_box[1] - s_box[3]) ** 2
            )  # 计算番茄顶部和果梗底部的距离
            if dist < min_dist:
                min_dist = dist
                best_stem_candidate = s_box

        # 2. 如果找到了最佳候选，则进行处理
        if best_stem_candidate is not None:
            s_box = best_stem_candidate

            # (处理逻辑与上一版类似，但现在是在一个经过验证的 "好" 框上进行)
            stem_crop = original_image[s_box[1] : s_box[3], s_box[0] : s_box[2]]
            gray_stem = cv2.cvtColor(stem_crop, cv2.COLOR_BGR2GRAY)
            blurred_stem = cv2.GaussianBlur(gray_stem, (5, 5), 0)
            _, binary_stem = cv2.threshold(blurred_stem, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed_stem = cv2.morphologyEx(binary_stem, cv2.MORPH_CLOSE, kernel)
            opened_stem = cv2.morphologyEx(closed_stem, cv2.MORPH_OPEN, kernel)
            edges = cv2.Canny(opened_stem, 50, 150)

            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                moments = cv2.moments(largest_contour)
                if moments["m00"] != 0:
                    cX = int(moments["m10"] / moments["m00"])
                    cY = int(moments["m01"] / moments["m00"])

                    cutting_point_x = s_box[0] + cX
                    cutting_point_y = s_box[1] + cY
                    cutting_points.append((cutting_point_x, cutting_point_y))

                    # 可视化成功的结果
                    cv2.rectangle(vis_image, (m_box[0], m_box[1]), (m_box[2], m_box[3]), (0, 255, 0), 2)
                    cv2.rectangle(vis_image, (s_box[0], s_box[1]), (s_box[2], s_box[3]), (255, 100, 0), 2)
                    cv2.line(vis_image, get_box_center(m_box), get_box_center(s_box), (255, 255, 0), 2)
                    cv2.circle(vis_image, (cutting_point_x, cutting_point_y), 10, (0, 0, 255), -1)
                    cv2.putText(
                        vis_image,
                        "CUT",
                        (cutting_point_x + 15, cutting_point_y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

    return vis_image, cutting_points


# --- 主程序入口 ---
if __name__ == "__main__":
    model_path = "path/to/your/best.pt"  # ！！！！！！<--- 修改这里
    image_path_to_test = "path/to/your/test_image.jpg"  # ！！！！！！<--- 修改这里 (使用你给出的那种失败的图片)

    try:
        yolo_model = YOLO(model_path)
    except Exception as e:
        print(f"加载模型失败: {e}")
        exit()

    visualized_image, all_cutting_points = find_cutting_point_robust(image_path_to_test, yolo_model)

    if visualized_image is not None:
        print("\n找到的剪切点坐标 (x, y):")
        if all_cutting_points:
            for i, point in enumerate(all_cutting_points):
                print(f"  剪切点 {i + 1}: {point}")
        else:
            print("  未找到通过验证的有效剪切点。")

        output_path = "cutting_point_robust_result.jpg"
        cv2.imwrite(output_path, visualized_image)
        print(f"\n结果已保存到: {output_path}")

        # 显示图片...
