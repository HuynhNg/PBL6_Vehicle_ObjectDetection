# # controller.py
# import os
# import shutil
# from fastapi import UploadFile
# import asyncio
# import cv2

# ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
# TARGET_CLASSES = ["car", "motorbike", "bus", "truck"]

# def is_allowed_file(filename: str):
#     """Kiểm tra xem phần mở rộng của tệp có hợp lệ không."""
#     return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# async def save_upload_file_chunked(upload_file: UploadFile, destination: str):
#     """
#     Lưu tệp tải lên theo từng đoạn (chunk) để đảm bảo toàn vẹn dữ liệu.
#     Đây là cách làm an toàn cho môi trường bất đồng bộ.
#     """
#     try:
#         with open(destination, "wb") as buffer:
#             while content := await upload_file.read(1024 * 1024): # Đọc 1MB mỗi lần
#                 buffer.write(content)
#     except Exception as e:
#         if os.path.exists(destination):
#             os.remove(destination)
#         raise e
#     finally:
#         await upload_file.close()
#     return destination

# async def fix_video_metadata(file_path: str) -> bool:
#     """
#     Sử dụng FFmpeg để sửa metadata của video bằng cách remuxing.
#     Nó tạo lại container MP4, thường sửa các lỗi do tải lên không hoàn chỉnh.
#     """
#     temp_output_path = file_path + ".fixed.mp4"
#     command = [
#         'ffmpeg', '-y', '-i', file_path, '-c', 'copy', '-map', '0',
#         '-movflags', '+faststart', temp_output_path
#     ]
#     print(f"Đang thử sửa video: {file_path}")
#     try:
#         proc = await asyncio.create_subprocess_exec(
#             *command,
#             stdout=asyncio.subprocess.PIPE,
#             stderr=asyncio.subprocess.PIPE
#         )
#         stdout, stderr = await proc.communicate()
#         if proc.returncode == 0:
#             os.remove(file_path)
#             os.rename(temp_output_path, file_path)
#             print(f"✅ Sửa video thành công: {file_path}")
#             return True
#         else:
#             error_message = stderr.decode('utf-8', errors='ignore').strip()
#             print(f"❌ Lỗi khi sửa video với FFmpeg: {error_message}")
#             if os.path.exists(temp_output_path):
#                 os.remove(temp_output_path)
#             return False
#     except FileNotFoundError:
#         print("❌ LỖI NGHIÊM TRỌNG: Lệnh 'ffmpeg' không được tìm thấy.")
#         print("Hãy chắc chắn rằng bạn đã cài đặt FFmpeg và thêm nó vào biến môi trường PATH.")
#         return False
#     except Exception as e:
#         print(f"❌ Lỗi ngoại lệ khi chạy FFmpeg: {e}")
#         if os.path.exists(temp_output_path):
#             os.remove(temp_output_path)
#         return False

# # THAY ĐỔI: Thêm tham số 'device'
# async def run_video_processing(model, tracker, device: str, input_path: str, output_path: str):
#     """
#     Hàm xử lý video: chạy YOLO và DeepSORT trên mỗi frame sử dụng thiết bị được chỉ định.
#     """
#     if not model:
#         raise RuntimeError("Model YOLO chưa được tải, không thể xử lý video.")

#     cap = cv2.VideoCapture(input_path)
#     if not cap.isOpened():
#         raise RuntimeError(f"Không thể mở video tại {input_path}")

#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

#     print(f"▶️  Bắt đầu xử lý video trên {device.upper()}: {os.path.basename(input_path)}")
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # THAY ĐỔI: Thêm device='cuda' hoặc device='cpu' khi gọi model
#         results = model(frame, verbose=False, device=device)[0]
        
#         detections = []
#         # Chuyển kết quả về CPU để xử lý bằng OpenCV và numpy
#         for box in results.boxes.cpu():
#             x1, y1, x2, y2 = map(int, box.xyxy[0].numpy())
#             conf = float(box.conf.numpy()[0])
#             cls_name = model.names[int(box.cls.numpy()[0])]

#             if cls_name not in TARGET_CLASSES:
#                 continue
#             detections.append([[x1, y1, x2 - x1, y2 - y1], conf, cls_name])

#         # DeepSORT thường chạy trên CPU nhưng được hưởng lợi từ ONNX-GPU nếu cài đặt
#         tracks = tracker.update_tracks(detections, frame=frame)

#         for track in tracks:
#             if not track.is_confirmed():
#                 continue

#             track_id = track.track_id
#             x1, y1, x2, y2 = map(int, track.to_ltrb())
#             label = track.get_det_class()

#             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             cv2.putText(frame, f"{label} ID-{track_id}", (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
#         out.write(frame)

#     cap.release()
#     out.release()
#     print(f"✅ Xử lý hoàn tất. Video đã lưu tại: {output_path}")

# controller.py

import os
import shutil
from fastapi import UploadFile
import asyncio
import cv2

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
TARGET_CLASSES = ["car", "motorbike", "bus", "truck"]

def is_allowed_file(filename: str):
    """Kiểm tra xem phần mở rộng của tệp có hợp lệ không."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

async def save_upload_file_chunked(upload_file: UploadFile, destination: str):
    """Lưu tệp tải lên theo từng đoạn để đảm bảo toàn vẹn dữ liệu."""
    try:
        with open(destination, "wb") as buffer:
            while content := await upload_file.read(1024 * 1024): # Đọc 1MB mỗi lần
                buffer.write(content)
    except Exception as e:
        if os.path.exists(destination):
            os.remove(destination)
        raise e
    finally:
        await upload_file.close()
    return destination

async def run_video_processing(model, tracker, device: str, input_path: str, output_path: str):
    """
    Hàm xử lý video: chạy YOLO và DeepSORT trên mỗi frame sử dụng thiết bị được chỉ định.
    """
    if not model:
        raise RuntimeError("Model YOLO chưa được tải, không thể xử lý video.")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video tại {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # SỬA ĐỔI QUAN TRỌNG: Thay đổi codec để tương thích với trình duyệt web
    # fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"▶️  Bắt đầu xử lý video trên {device.upper()}: {os.path.basename(input_path)}")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Thêm device='cuda' hoặc device='cpu' khi gọi model
        results = model(frame, verbose=False, device=device)[0]
        
        detections = []
        # Chuyển kết quả về CPU để xử lý bằng OpenCV và numpy
        for box in results.boxes.cpu():
            x1, y1, x2, y2 = map(int, box.xyxy[0].numpy())
            conf = float(box.conf.numpy()[0])
            cls_name = model.names[int(box.cls.numpy()[0])]

            if cls_name not in TARGET_CLASSES:
                continue
            detections.append([[x1, y1, x2 - x1, y2 - y1], conf, cls_name])

        tracks = tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            label = track.get_det_class()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ID-{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
        out.write(frame)

    cap.release()
    out.release()
    print(f"✅ Xử lý hoàn tất. Video đã lưu tại: {output_path}")