from ultralytics import YOLO
import torch
import os
import time


def main():
    video_yolu = r"2021.mp4"

    # Kullanmak istediğin modele göre bunu değiştir:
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
    if cuda_aktif:
        print("GPU adı:", torch.cuda.get_device_name(0))
    print("Kullanılan cihaz:", cihaz)

    print("Model yükleniyor...")
    model = YOLO(model_yolu)

    start = time.time()

    results = model.predict(
        source=video_yolu,
        device=cihaz,
        save=True,

        # Hız / kalite dengesi
        imgsz=1280,      # drone görüntülerinde küçük nesneler için daha iyi
        conf=0.20,       # düşük tutup kaçırmayı azaltıyoruz

        # Performans
        half=cuda_aktif, # sadece CUDA varsa FP16 kullan
        vid_stride=2,    # her 2 kareden 1'ini işle -> daha hızlı

        # Çıktı ayarları
        stream=False,
        project="runs",
        name="yolov8x-visdrone",
        exist_ok=True,

        # Görüntü üstüne çizim ayarları
        show=False,
        verbose=True
    )

    end = time.time()

    print("\nTahmin tamamlandı")
    print("Toplam süre:", round(end - start, 2), "saniye") #Toplam süre: 218.38 saniye
    print("Çıktı klasörü: runs/yolov8x-visdrone")


if __name__ == "__main__":
    main()