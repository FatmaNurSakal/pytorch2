from ultralytics import YOLO
import torch
import os
import time


def main():
    video_yolu = r"2021.mp4"
    model_yolu = r"models/yolov8x-visdrone.pt"

    if not os.path.exists(video_yolu):
        print(f"Video bulunamadı: {video_yolu}")
        return

    if not os.path.exists(model_yolu):
        print(f"Model dosyası bulunamadı: {model_yolu}")
        return

    cuda_aktif = torch.cuda.is_available()
    cihaz = 0 if cuda_aktif else "cpu"

    print("CUDA aktif mi?:", cuda_aktif)
    print("Kullanılan cihaz:", cihaz)

    model = YOLO(model_yolu)

    start = time.time()

    model.predict(
        source=video_yolu,
        device=cihaz,
        save=True,
        imgsz=960,       # 1280 yerine daha hızlı
        conf=0.25,
        half=cuda_aktif,
        vid_stride=3,    # daha hızlı
        stream=False,
        project="runs",
        name="yolov8x-visdrone-fast",
        exist_ok=True
    )

    end = time.time()

    print("Bitti")
    print("Süre:", round(end - start, 2), "sn")
    print("Çıktı: runs/yolov8x-visdrone-fast")


if __name__ == "__main__":
    main()