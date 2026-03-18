"""Đếm phương tiện giao thông trong video đường phố.

Script này nhận đầu vào là một video và xuất ra video có vẽ hộp bao quanh
các xe được phát hiện kèm theo số lượng phương tiện riêng biệt đã xuất hiện.

Ưu tiên sử dụng YOLO (nếu đã cài ultralytics), nếu không sẽ dùng
phương pháp trừ nền + theo dõi đường viền.

Cách dùng:
    python vehicle_counter.py --video plate_test.mp4

Yêu cầu:
    pip install opencv-python
    pip install ultralytics   # tùy chọn, cho kết quả phát hiện tốt hơn

"""

import argparse
import collections
import glob
import math
import os
import sys

import cv2


def _segment_intersects_segment(p1, p2, q1, q2):
    """Trả về True nếu đoạn thẳng p1-p2 giao với đoạn thẳng q1-q2."""

    def _orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_segment(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)

    if o1 == 0 and _on_segment(p1, p2, q1):
        return True
    if o2 == 0 and _on_segment(p1, p2, q2):
        return True
    if o3 == 0 and _on_segment(q1, q2, p1):
        return True
    if o4 == 0 and _on_segment(q1, q2, p2):
        return True

    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _bbox_intersects_segment(bbox, p1, p2):
    """Trả về True nếu hộp bao (bbox) giao với đoạn thẳng p1-p2."""
    x1, y1, x2, y2 = bbox
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    edges = [ (corners[i], corners[(i+1)%4]) for i in range(4) ]
    for e1, e2 in edges:
        if _segment_intersects_segment(p1, p2, e1, e2):
            return True
    return False


class CentroidTracker:
    """Bộ theo dõi đơn giản dựa trên tâm (centroid) để gán ID cho các vật thể di chuyển."""

    def __init__(self, max_disappeared=30, max_distance=50):
        self.next_object_id = 0
        self.objects = {}       # object_id -> tâm (centroid)
        self.disappeared = {}   # object_id -> số khung hình đã mất dấu
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        # Đăng ký một vật thể mới với tâm đã cho
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        # Xóa vật thể khỏi danh sách theo dõi
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, input_centroids):
        # Cập nhật trạng thái theo dõi với danh sách tâm mới từ khung hình hiện tại
        if len(input_centroids) == 0:
            # Không có vật thể nào phát hiện được, tăng biến đếm mất dấu
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        if len(self.objects) == 0:
            # Chưa có vật thể nào, đăng ký tất cả tâm mới
            for centroid in input_centroids:
                self.register(centroid)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Tính ma trận khoảng cách giữa các tâm cũ và tâm mới
        distances = []
        for oc in object_centroids:
            row = [math.hypot(oc[0] - ic[0], oc[1] - ic[1]) for ic in input_centroids]
            distances.append(row)

        rows = list(range(len(distances)))
        cols = list(range(len(distances[0])))

        used_rows = set()
        used_cols = set()

        # Ghép đôi tâm cũ với tâm mới theo khoảng cách nhỏ nhất
        for _ in range(min(len(rows), len(cols))):
            min_dist = float("inf")
            min_r, min_c = None, None
            for r in rows:
                if r in used_rows:
                    continue
                for c in cols:
                    if c in used_cols:
                        continue
                    if distances[r][c] < min_dist:
                        min_dist = distances[r][c]
                        min_r, min_c = r, c
            if min_r is None or min_c is None:
                break
            # Bỏ qua cặp nếu khoảng cách vượt ngưỡng tối đa
            if min_dist > self.max_distance:
                break
            object_id = object_ids[min_r]
            self.objects[object_id] = input_centroids[min_c]
            self.disappeared[object_id] = 0

            used_rows.add(min_r)
            used_cols.add(min_c)

        unused_rows = [r for r in rows if r not in used_rows]
        unused_cols = [c for c in cols if c not in used_cols]

        if len(object_centroids) >= len(input_centroids):
            # Có vật thể cũ không khớp được, tăng biến đếm mất dấu
            for r in unused_rows:
                object_id = object_ids[r]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
        else:
            # Có tâm mới chưa được gán, đăng ký chúng như vật thể mới
            for c in unused_cols:
                self.register(input_centroids[c])

        return self.objects


def parse_args():
    parser = argparse.ArgumentParser(description="Đếm phương tiện trong video khi qua đường đếm.")
    parser.add_argument(
        "--video",
        help="Đường dẫn tới file video đầu vào (mặc định: plate_test.mp4 nếu có)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Diện tích đường viền tối thiểu để tính là phương tiện (đơn vị pixel) (chỉ dùng cho chế độ trừ nền)",
    )
    parser.add_argument(
        "--line-position",
        type=float,
        default=0.5,
        help="Vị trí chuẩn hóa (0..1) của đường đếm (0=trên cùng, 1=dưới cùng)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Hiển thị cửa sổ debug với mặt nạ trung gian và overlay theo dõi",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Không hiển thị cửa sổ giao diện (hữu ích khi chạy không có màn hình)",
    )
    parser.add_argument(
        "--no-yolo",
        action="store_true",
        help="Tắt YOLO và dùng phương pháp trừ nền thay thế",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Đường dẫn file video đầu ra có chú thích kết quả",
    )
    parser.add_argument(
        "--yolo-model",
        default="yolov8n.pt",
        help="Tên hoặc đường dẫn mô hình YOLO (định dạng ultralytics)",
    )
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.25,
        help="Ngưỡng độ tin cậy phát hiện của YOLO",
    )
    parser.add_argument(
        "--yolo-classes",
        default="car,truck,bus,motorcycle",
        help="Danh sách tên lớp COCO cần phát hiện, phân cách bằng dấu phẩy (chỉ dùng cho chế độ YOLO)",
    )
    return parser.parse_args()


def _build_allowed_class_ids(model, class_names):
    # Xây dựng tập hợp ID lớp được phép từ tên lớp do người dùng cung cấp
    lower_allowed = {c.strip().lower() for c in class_names.split(",") if c.strip()}
    return {cid for cid, name in model.names.items() if name.lower() in lower_allowed}


def main():
    args = parse_args()

    # Nếu không có đường dẫn video, cho người dùng chọn từ thư mục Input/
    if not args.video:
        base_dir = os.path.join(os.path.dirname(__file__), "Input")
        candidates = []
        for ext in ("mp4", "avi", "mov", "mkv"):
            candidates.extend(glob.glob(os.path.join(base_dir, f"*.{ext}")))

        if not candidates:
            print(f"LỖI: Không có --video và không tìm thấy file video nào trong {base_dir}.")
            print("Cách dùng: python vehicle_counter.py --video <đường_dẫn_video>")
            return

        candidates = sorted(candidates)
        print("Các file video có sẵn:")
        for i, path in enumerate(candidates, start=1):
            print(f"  {i}: {os.path.basename(path)}")

        try:
            choice = input(f"Chọn video [1-{len(candidates)}] (mặc định 1): ").strip()
        except Exception:
            choice = "1"

        if choice.isdigit() and 1 <= int(choice) <= len(candidates):
            args.video = candidates[int(choice) - 1]
        else:
            args.video = candidates[0]

        print(f"THÔNG TIN: Đang dùng video: {args.video}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"LỖI: Không thể mở video: {args.video}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Tính tọa độ Y của đường đếm dựa trên tỉ lệ đã chỉ định
    counting_line_y = int(frame_height * args.line_position)

    use_yolo = not args.no_yolo
    yolo_model = None
    allowed_class_ids = set()

    if use_yolo:
        try:
            from ultralytics import YOLO
        except ImportError:
            print("CẢNH BÁO: Chưa cài ultralytics; chuyển sang dùng phương pháp trừ nền.")
            use_yolo = False

    if use_yolo:
        yolo_model = YOLO(args.yolo_model)
        allowed_class_ids = _build_allowed_class_ids(yolo_model, args.yolo_classes)
        if not allowed_class_ids:
            print(f"LỖI: Không tìm thấy tên lớp hợp lệ trong --yolo-classes='{args.yolo_classes}'")
            print(f"Các lớp có sẵn: {', '.join(yolo_model.names.values())}")
            sys.exit(1)

    back_sub = None
    if not use_yolo:
        # Khởi tạo bộ trừ nền MOG2
        back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

    tracker = CentroidTracker(max_disappeared=30, max_distance=60)

    fps = cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))

    # Bộ đếm số lượng theo từng loại phương tiện
    class_counts = collections.Counter()

    object_positions = {}   # object_id -> (x, y)
    object_state = {}       # object_id -> {"counted": bool}
    # Lưu loại phương tiện (tên lớp) cho mỗi ID đang theo dõi
    object_labels = {}      # object_id -> tên lớp dạng chuỗi
    cross_count = 0         # Tổng số phương tiện đã qua đường đếm

    show_cross_line = False  # Cờ hiển thị đường đếm chéo

    # Chế độ đường đếm: "cheo" = đường chéo (mặc định), "ngang" = đường ngang
    line_mode = "cheo"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detections: danh sách (tâm, hộp_bao, nhãn)
        detections = []
        debug_mask = None

        if use_yolo:
            # Chạy YOLO để phát hiện phương tiện trong khung hình
            results = yolo_model(frame, conf=args.yolo_conf, verbose=False)
            for res in results:
                boxes = res.boxes
                for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                    if int(cls) not in allowed_class_ids:
                        continue
                    x1, y1, x2, y2 = map(int, box)
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    # Lấy tên lớp dạng chuỗi dễ đọc
                    vehicle_type = yolo_model.names[int(cls)]
                    detections.append(((cx, cy), (x1, y1, x2, y2), vehicle_type))

                    if args.debug:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"{vehicle_type}:{float(conf):.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            # Áp dụng trừ nền để lấy mặt nạ chuyển động
            debug_mask = back_sub.apply(frame)
            _, debug_mask = cv2.threshold(debug_mask, 244, 255, cv2.THRESH_BINARY)

            # Làm sạch nhiễu bằng phép toán hình thái học
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            debug_mask = cv2.morphologyEx(debug_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            debug_mask = cv2.morphologyEx(debug_mask, cv2.MORPH_OPEN, kernel, iterations=1)

            # Tìm đường viền các vùng chuyển động
            contours, _ = cv2.findContours(debug_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) < args.min_area:
                    continue  # Bỏ qua đường viền quá nhỏ
                x, y, w, h = cv2.boundingRect(cnt)
                cx = int(x + w / 2)
                cy = int(y + h / 2)
                # Chế độ trừ nền không có thông tin lớp
                detections.append(((cx, cy), (x, y, x + w, y + h), "vehicle"))

        centroids = [c for c, _, _ in detections]
        objects = tracker.update(centroids)

        # Xóa trạng thái của các vật thể đã biến mất
        current_ids = set(objects.keys())
        removed_ids = set(object_positions.keys()) - current_ids
        for rid in removed_ids:
            object_positions.pop(rid, None)
            object_labels.pop(rid, None)

        for object_id, centroid in objects.items():
            cx, cy = centroid
            prev_pos = object_positions.get(object_id)

            # Tìm detection gần nhất để gán nhãn loại phương tiện
            best_bbox = None
            best_label = object_labels.get(object_id, "vehicle")
            best_dist = float("inf")
            for det_centroid, bbox, vehicle_type in detections:
                dist = math.hypot(det_centroid[0] - cx, det_centroid[1] - cy)
                if dist < best_dist:
                    best_dist = dist
                    best_bbox = bbox
                    best_label = vehicle_type

            # Giữ nguyên nhãn đã gán lần đầu (lần khớp đầu tiên có độ tin cậy cao)
            object_labels[object_id] = best_label

            # Đếm phương tiện khi TÂM bounding box chạm vào đường đếm (chéo hoặc ngang)
            state = object_state.setdefault(object_id, {"counted": False, "prev_cx": None, "prev_cy": None})
            prev_cx = state["prev_cx"]
            prev_cy = state["prev_cy"]

            if not state["counted"] and prev_cx is not None:
                frame_cx = frame_width // 2
                frame_cy = frame_height // 2

                if line_mode == "cheo":
                    # Kiểm tra tâm vừa đi qua đường chéo (góc trên trái -> tâm màn hình -> cạnh phải giữa)
                    line_a1 = (0, 0)
                    line_a2 = (frame_cx, frame_cy)
                    line_b1 = (frame_cx, frame_cy)
                    line_b2 = (frame_width, frame_cy)
                    touched = (
                        _segment_intersects_segment((prev_cx, prev_cy), (cx, cy), line_a1, line_a2)
                        or _segment_intersects_segment((prev_cx, prev_cy), (cx, cy), line_b1, line_b2)
                    )
                else:
                    # Kiểm tra tâm vừa đi qua đường ngang
                    line_h1 = (0, counting_line_y)
                    line_h2 = (frame_width, counting_line_y)
                    touched = _segment_intersects_segment((prev_cx, prev_cy), (cx, cy), line_h1, line_h2)

                if touched:
                    class_counts[best_label] += 1
                    cross_count += 1
                    state["counted"] = True

            state["prev_cx"] = cx
            state["prev_cy"] = cy

            object_positions[object_id] = (cx, cy)

            # Màu hộp và chữ mặc định là xanh lá
            box_color = (0, 255, 0)
            id_x, id_y = cx - 10, cy - 10
            if best_bbox is not None:
                x1, y1, x2, y2 = best_bbox

                # Đặt màu hộp theo loại phương tiện
                vtype = object_labels.get(object_id, "vehicle").lower()
                if "bus" in vtype:
                    box_color = (255, 0, 0)   # xanh dương cho xe buýt
                elif "truck" in vtype:
                    box_color = (0, 0, 255)   # đỏ cho xe tải

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                id_x, id_y = x1 + 5, y1 - 10

            # Vẽ tâm và nhãn CHỈ KHI có detection thực sự (best_bbox != None)
            # Nếu không có bbox, xe đang "mất dấu" — không vẽ gì để tránh đọng ảnh
            if best_bbox is None:
                continue

            # Tâm được dùng để đếm nhưng không hiển thị lên màn hình
            # cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)   # chấm trắng
            # cv2.circle(frame, (cx, cy), 5, box_color, 1)          # viền màu theo loại xe
            # Vẽ nhãn "ID N  loại_phương_tiện" bên cạnh hộp bao
            display_label = f"ID {object_id}  {object_labels[object_id]}"
            cv2.putText(
                frame,
                display_label,
                (id_x, id_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color,
                2,
            )

        # Vẽ đường đếm (bật/tắt bằng phím 'c', đổi chế độ bằng phím 'l')
        if show_cross_line:
            center_x = frame_width // 2
            center_y = frame_height // 2
            if line_mode == "cheo":
                # Vẽ đường chéo: góc trên trái -> tâm -> cạnh phải giữa
                cv2.line(frame, (0, 80), (center_x, center_y), (255, 255, 0), 2)
                cv2.line(frame, (center_x, center_y), (frame_width, center_y), (255, 255, 0), 2)
                mode_label = "Duong dem: CHEO  [L de doi]"
            else:
                # Vẽ đường ngang nằm giữa khung hình
                cv2.line(frame, (0, counting_line_y), (frame_width, counting_line_y), (0, 255, 255), 2)
                mode_label = "Duong dem: NGANG  [L de doi]"
            # Hiển thị nhãn chế độ đường đếm ở góc trên phải
            (tw, th), _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(frame, mode_label, (frame_width - tw - 10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # Hiển thị tổng số đếm trên khung hình (chữ xanh lá)
        per_class = ", ".join([f"{k}:{v}" for k, v in class_counts.items()])
        info = f"Da dem: {cross_count} ({per_class})"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        out_writer.write(frame)

        if not args.no_display:
            cv2.imshow("Khung hình", frame)
            if args.debug and debug_mask is not None:
                cv2.imshow("Mặt nạ", debug_mask)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break   # Nhấn 'q' để thoát
            if key == ord("c"):
                show_cross_line = not show_cross_line  # Nhấn 'c' để bật/tắt hiển thị đường đếm
            if key == ord("l"):
                # Nhấn 'l': đổi chế độ đường, reset video về đầu, xóa toàn bộ bộ đếm
                if line_mode == "cheo":
                    line_mode = "ngang"
                    print("THONG TIN: Chuyen sang duong dem NGANG - video va bo dem da reset.")
                else:
                    line_mode = "cheo"
                    print("THONG TIN: Chuyen sang duong dem CHEO - video va bo dem da reset.")

                # Reset video về khung đầu tiên
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                # Xóa toàn bộ bộ đếm và trạng thái theo dõi
                cross_count = 0
                class_counts.clear()
                object_state.clear()
                object_positions.clear()
                object_labels.clear()
                tracker = CentroidTracker(max_disappeared=30, max_distance=60)

                # Khởi động lại bộ trừ nền nếu đang dùng (tránh ghost từ nền cũ)
                if not use_yolo:
                    back_sub = cv2.createBackgroundSubtractorMOG2(
                        history=500, varThreshold=50, detectShadows=True
                    )

                # Khởi động lại file video đầu ra (ghi đè từ đầu)
                out_writer.release()
                out_writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))

    cap.release()
    out_writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    print("--- Kết quả đếm phương tiện ---")
    print(f"Chế độ đường đếm cuối cùng: {'CHÉO' if line_mode == 'cheo' else 'NGANG'}")
    print(f"Tổng số đã đếm (chạm đường): {cross_count}")
    for label, cnt in class_counts.items():
        print(f"  {label}: {cnt}")
    print(f"Video đầu ra có chú thích đã được ghi vào: {args.output}")


if __name__ == "__main__":
    main()