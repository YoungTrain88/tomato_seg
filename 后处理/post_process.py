import cv2
import numpy as np
from ultralytics import YOLO
import math

def calculate_distance(box1_center, box2_center):
    """计算两个中心点之间的欧氏距离"""
    return math.sqrt((box1_center[0] - box2_center[0])**2 + (box1_center[1] - box2_center[1])**2)

def get_box_center(box):
    """获取边界框的中心点坐标"""
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def find_cutting_point_refined(image_path, model, conf_threshold=0.5):
    """
    主函数：加载图像，运行YOLO检测，并找到成熟番茄串的剪切点。
    此版本加入了对圆柱形/长条形、垂直/斜向下的果梗的精细化处理。

    Args:
        image_path (str): 输入图像的路径。
        model (YOLO): 加载好的YOLO模型。
        conf_threshold (float): 用于过滤检测结果的置信度阈值。

    Returns:
        tuple: (处理后的图像, 剪切点列表)
    """
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"错误: 无法读取图像 {image_path}")
        return None, []
        
    results = model.predict(original_image, conf=conf_threshold, verbose=False) # verbose=False 减少控制台输出

    class_names = model.names
    print(f"模型类别: {class_names}")
    
    mature_boxes = []
    stem_boxes = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        coords = box.xyxy[0].cpu().numpy().astype(int)
        
        if class_name == 'mature':
            mature_boxes.append(coords)
        elif class_name == 'stem':
            stem_boxes.append(coords)

    if not mature_boxes:
        print("未检测到成熟的番茄串。")
        return original_image, []

    if not stem_boxes:
        print("未检测到任何果梗。")
        return original_image, []

    mature_stem_pairs = []
    for m_box in mature_boxes:
        m_center = get_box_center(m_box)
        best_stem = None
        min_dist = float('inf')

        for s_box in stem_boxes:
            s_center = get_box_center(s_box)
            
            # 改进关联条件: 果梗大部分在番茄串上方或与其顶部对齐
            # 我们可以更灵活一些，比如果梗的中心Y坐标应该在成熟番茄框的上半部分或上方
            # 或者果梗的底部Y坐标不低于成熟番茄框的顶部Y坐标太多
            # 这里保持一个相对简单的判断，果梗中心Y在成熟番茄中心Y上方
            if s_center[1] < m_center[1]: 
                dist = calculate_distance(m_center, s_center)
                if dist < min_dist:
                    min_dist = dist
                    best_stem = s_box
        
        if best_stem is not None:
            mature_stem_pairs.append((m_box, best_stem))

    cutting_points = []
    vis_image = original_image.copy()

    for m_box, s_box in mature_stem_pairs:
        x1, y1, x2, y2 = s_box
        stem_crop = original_image[y1:y2, x1:x2]

        if stem_crop.size == 0 or stem_crop.shape[0] == 0 or stem_crop.shape[1] == 0:
            print(f"裁剪的果梗区域为空或无效: {s_box}")
            continue

        gray_stem = cv2.cvtColor(stem_crop, cv2.COLOR_BGR2GRAY)
        blurred_stem = cv2.GaussianBlur(gray_stem, (5, 5), 0)
        
        # 使用Otsu's二值化，自动确定阈值，对前景（果梗）和背景进行区分
        # 适用于果梗与背景对比度明显的情况
        _, binary_stem = cv2.threshold(blurred_stem, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 形态学操作：
        # 定义一个长的、窄的结构元素，以匹配果梗的形状（垂直或斜向下）
        # kernel_length = max(1, min(stem_crop.shape[0], stem_crop.shape[1]) // 5) # 结构元素长度与果梗短边相关
        kernel_length = max(3, min(stem_crop.shape[0], stem_crop.shape[1]) // 5) # 结构元素长度
        
        # 假设果梗是垂直或斜向的，使用一个垂直的矩形结构元素
        # 如果果梗偏斜，可以尝试不同的角度，或者使用通用矩形
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_length)) # 垂直方向
        
        # 闭运算：连接断裂的边缘，并去除小的噪点
        closed_stem = cv2.morphologyEx(binary_stem, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # 开运算：进一步去除小噪点和细小的连接
        opened_stem = cv2.morphologyEx(closed_stem, cv2.MORPH_OPEN, kernel, iterations=1)

        # 再次进行Canny边缘检测，这次是在处理后的二值图上进行，效果会更聚焦
        edges = cv2.Canny(opened_stem, 50, 150) # Canny阈值可能需要再次微调
        
        # 寻找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            print(f"在果梗区域 {s_box} 中未找到有效轮廓。")
            continue

        # 找到最大的轮廓（假设最大的轮廓就是果梗本身）
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 绘制轮廓以便调试
        # cv2.drawContours(stem_crop, [largest_contour], -1, (0, 255, 255), 1) # 黄色，画在裁剪图上

        # 计算最大轮廓的质心 (在裁剪图中的坐标)
        moments = cv2.moments(largest_contour)
        if moments["m00"] != 0:
            cX = int(moments["m10"] / moments["m00"])
            cY = int(moments["m01"] / moments["m00"])

            # 进一步精炼剪切点：
            # 对于长条形的果梗，质心可能偏向中间。
            # 如果我们希望在果梗的顶部（靠近主藤）剪切，可以进行修正。
            # 比如，将质心向上移动一部分距离，或者找到果梗轮廓的最上端点。
            
            # 方案1: 简单向上偏移
            # cY_adjusted = max(0, cY - int(stem_crop.shape[0] * 0.2)) # 向上偏移20%果梗高度
            
            # 方案2: 寻找轮廓最上方的点（更精确）
            # 获取所有轮廓点
            contour_points = largest_contour.reshape(-1, 2)
            if contour_points.shape[0] > 0:
                # 找到所有点的y坐标的最小值
                top_most_y_in_crop = np.min(contour_points[:, 1])
                # 将剪切点设为X方向质心，Y方向最上方的点，并稍微向下偏移一点（以免剪到主藤）
                cY_final = int(top_most_y_in_crop + stem_crop.shape[0] * 0.05) # 从最顶端向下偏移5%
                cX_final = cX # X方向仍然取质心
            else: # 如果轮廓点为空，回退到质心
                cX_final, cY_final = cX, cY
            
            # 将坐标转换回原始图像坐标系
            cutting_point_x = x1 + cX_final
            cutting_point_y = y1 + cY_final
            cutting_points.append((cutting_point_x, cutting_point_y))

            # 可视化结果
            cv2.rectangle(vis_image, (m_box[0], m_box[1]), (m_box[2], m_box[3]), (0, 255, 0), 2)
            cv2.putText(vis_image, 'mature', (m_box[0], m_box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.rectangle(vis_image, (s_box[0], s_box[1]), (s_box[2], s_box[3]), (0, 165, 255), 2)
            cv2.putText(vis_image, 'stem_refined', (s_box[0], s_box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            m_center_vis = get_box_center(m_box)
            s_center_vis = get_box_center(s_box)
            cv2.line(vis_image, m_center_vis, s_center_vis, (255, 255, 0), 2)

            cv2.circle(vis_image, (cutting_point_x, cutting_point_y), 10, (0, 0, 255), -1)
            cv2.putText(vis_image, 'CUT HERE', (cutting_point_x + 15, cutting_point_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            print(f"在果梗区域 {s_box} 中计算矩失败 (m00 为零)。")

    return vis_image, cutting_points


if __name__ == '__main__':
    # ==================== 使用说明 ====================
    # 1. 指定你的模型路径
    #    请确保这个模型已经训练好了，并且能够识别 'mature' 和 'stem'
    model_path = 'path/to/your/best.pt'  # ！！！！！！<--- 修改这里
    
    # 2. 指定你要测试的图像路径
    image_path_to_test = 'path/to/your/test_image.jpg' # ！！！！！！<--- 修改这里
    
    # 3. 加载模型
    try:
        yolo_model = YOLO(model_path)
    except Exception as e:
        print(f"加载模型失败: {e}")
        exit()

    # 4. 执行函数
    visualized_image, all_cutting_points = find_cutting_point_refined(image_path_to_test, yolo_model)

    # 5. 显示和保存结果
    if visualized_image is not None:
        print("\n找到的剪切点坐标 (x, y):")
        if all_cutting_points:
            for i, point in enumerate(all_cutting_points):
                print(f"  剪切点 {i+1}: {point}")
        else:
            print("  未找到有效的剪切点。")

        output_path = 'cutting_point_refined_result.jpg'
        cv2.imwrite(output_path, visualized_image)
        print(f"\n结果已保存到: {output_path}")

        scale = 0.5 
        display_width = int(visualized_image.shape[1] * scale)
        display_height = int(visualized_image.shape[0] * scale)
        
        cv2.namedWindow('Refined Cutting Point Detection Result', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Refined Cutting Point Detection Result', display_width, display_height)
        cv2.imshow('Refined Cutting Point Detection Result', visualized_image)
        
        print("\n按任意键退出...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()