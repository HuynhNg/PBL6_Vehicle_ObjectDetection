# main.py

import os
import cv2
import shutil
import uuid
import traceback
import uvicorn
import torch
from fastapi import FastAPI, File, UploadFile, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from controller import is_allowed_file, save_upload_file_chunked, run_video_processing

# --- 1. Khởi tạo FastAPI ---
app = FastAPI(title="Traffic Analysis API")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
PROCESSED_FOLDER = os.path.join(STATIC_DIR, "processed")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
MODEL_PATH = "D:/2025/PBL6/Web/model_yolov8s_pretrain.pt" # Đảm bảo đường dẫn này chính xác

# Mount static và template
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# --- 2. Chọn thiết bị (GPU nếu có) và Load YOLOv8 ---
# Tự động chọn GPU nếu có CUDA, ngược lại dùng CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"✅ Sử dụng thiết bị: {device.upper()}")

try:
    # Truyền thiết bị đã chọn vào mô hình
    model = YOLO(MODEL_PATH)
    model.to(device)
    print("✅ Tải và chuyển mô hình YOLOv8 sang thiết bị thành công.")
except Exception as e:
    print(f"❌ Lỗi khi tải mô hình YOLO: {e}")
    model = None

# Khởi tạo DeepSORT tracker không cần thay đổi
tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0)
print("✅ Khởi tạo DeepSORT tracker thành công.")

TARGET_CLASSES = ["car", "motorbike", "bus", "truck"]
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_and_process_video(video: UploadFile = File(...)):
    if not is_allowed_file(video.filename):
        raise HTTPException(status_code=400, detail="Loại tệp không được hỗ trợ.")

    unique_id = uuid.uuid4().hex
    original_fn, extension = os.path.splitext(video.filename)
    
    input_filename = f"{original_fn}_{unique_id}{extension}"
    input_save_path = os.path.join(UPLOAD_FOLDER, input_filename)
    
    output_filename = f"processed_{input_filename}"
    output_save_path = os.path.join(PROCESSED_FOLDER, output_filename)

    try:
        await save_upload_file_chunked(video, input_save_path)
        # Truyền cả 'device' vào hàm xử lý
        await run_video_processing(model, tracker, device, input_save_path, output_save_path)

        density = 100 # Giữ nguyên giá trị mật độ
        
        headers = {
            "X-Traffic-Density": str(density),
            "Content-Disposition": f'inline; filename="{output_filename}"'
        }
        print(f"✅ Chuẩn bị gửi video đã xử lý: {output_save_path}")

        return FileResponse(
            path=output_save_path,
            media_type="video/mp4",
            headers=headers
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Lỗi server nội bộ: {str(e)}")
    finally:
        if os.path.exists(input_save_path):
            os.remove(input_save_path)

# --- 5. Main ---
def main():
    print("--- Kiểm tra môi trường PyTorch và CUDA ---")
    is_available = torch.cuda.is_available()
    print(f"CUDA khả dụng: {is_available}")

    if is_available:
        gpu_count = torch.cuda.device_count()
        print(f"Số lượng GPU tìm thấy: {gpu_count}")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Tên GPU: {gpu_name}")
        cuda_version = torch.version.cuda
        print(f"Phiên bản CUDA của PyTorch: {cuda_version}")
    else:
        print("Không tìm thấy GPU tương thích. PyTorch sẽ chạy trên CPU.")
    print("-----------------------------------------")
    
    # SỬA ĐỔI QUAN TRỌNG: Tắt reload để server không bị restart khi ghi file video
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)

if __name__ == "__main__":
    main()