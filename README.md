
---

# YOLO + PyTorch + CUDA Kurulum Rehberi (RTX 3060)

Bu rehberde Windows üzerinde **PyTorch + CUDA + Ultralytics YOLO kurulumu** ve **GPU'nun çalışıp çalışmadığını test etme** anlatılmaktadır.

---

# 1️⃣ Proje klasörü oluştur

Yeni bir klasör oluştur.

Örnek:

```
pytorch2
```

Klasöre sağ tık:

* **Open in Terminal**
  veya
* **Open with VS Code**

Daha sonra **VS Code terminalini kullanacağız.**

---

# 2️⃣ Python Virtual Environment oluştur

Terminale yaz:

```bash
python -m venv pytorch
```

Bu komut klasör içinde sanal ortam oluşturur.

---

# 3️⃣ Sanal ortama gir

Terminalde:

```bash
cd pytorch
cd Scripts
```

Sonra ortamı aktif et:

```bash
.\activate
```

Alternatif:

```bash
.\Activate.ps1
```

Eğer hata olursa:

```bash
..\Scripts\Activate.ps1
```

Terminal başında şöyle görünür:

```
(pytorch)
```

---

# 4️⃣ PyTorch (CUDA destekli) kur

RTX 3060 için CUDA 12.8 destekli PyTorch kurulumu:

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

---

# 5️⃣ Python interpreter kontrol et

VS Code'da:

```
Ctrl + Shift + P
```

yaz:

```
Python: Select Interpreter
```

Şu interpreter seçili olmalı:

```
Python 3.14.3 (pytorch)
.\pytorch\Scripts\python.exe
```

---

# 6️⃣ CUDA çalışıyor mu test et

Yeni dosya oluştur:

```
cudakuruldumu.py
```

Kod:

```python
import torch

print("CUDA kullanılabilir mi?:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU adı:", torch.cuda.get_device_name(0))
    print("CUDA sürümü:", torch.version.cuda)
else:
    print("CUDA aktif değil, CPU kullanılacak.")
```

---

# 7️⃣ Test çalıştır

Terminalde:

```bash
python cudakuruldumu.py
```

---

## Eğer CUDA doğru kurulduysa

Çıktı şöyle olur:

```
CUDA kullanılabilir mi?: True
GPU adı: NVIDIA GeForce RTX 3060
CUDA sürümü: 12.x
```

---

## Eğer CUDA çalışmıyorsa

```
CUDA kullanılabilir mi?: False
CUDA aktif değil, CPU kullanılacak.
```

Bu durumda PyTorch GPU kullanmıyordur.

---

# 8️⃣ pip güncelle

```bash
python -m pip install --upgrade pip
```

---

# 9️⃣ Ultralytics YOLO kur

```bash
pip install ultralytics
```

Bu paket YOLOv8 ve diğer YOLO modellerini içerir.

---

# 🔟 YOLO test dosyası oluştur

Yeni dosya oluştur:

```
test_visdrone.py
```

---

# 1️⃣1️⃣ VisDrone modeli kullanma

Drone görüntüleri için **VisDrone dataset ile eğitilmiş YOLO modelleri** kullanılabilir.

Örnek modeller HuggingFace üzerinde bulunabilir:

* `yolov8n-visdrone`
* `yolov8s-visdrone`
* `yolov5-visdrone.pt`
* `yolov7-visdrone.pt`

Bu modeller **drone / hava görüntüsü verileri ile eğitilmiştir.**

---

# 1️⃣2️⃣ YOLO test kodu

```python
from ultralytics import YOLO

model = YOLO("visdrone.pt")

results = model.predict(
    source="2021.mp4",
    imgsz=1280,
    conf=0.2,
    device=0,
    save=True
)
```

---

# 1️⃣3️⃣ Model çalıştır

Terminalde:

```bash
python test_visdrone.py
```

---

# 📦 VisDrone eğitilmiş model kaynakları

Hazır `.pt` modelleri şu platformlarda bulunabilir:

* HuggingFace
* GitHub
* Kaggle

Örnek:

```
https://huggingface.co/mshamrai/yolov8n-visdrone
```

veya

```
https://huggingface.co/ENOT-AutoDL/yolov8s_visdrone
```

Bu modeller **drone görüntülerinde araç, insan vb. küçük nesneleri daha iyi tespit eder.**

---

# 🧠 Notlar

Drone görüntülerinde:

* küçük nesneler
* yüksek çözünürlük
* farklı açı

olduğu için **COCO ile eğitilmiş modeller kötü sonuç verebilir.**

Bu yüzden **VisDrone dataset ile eğitilmiş modeller tercih edilmelidir.**

---

# 🚀 Önerilen kullanım

Genelde model boyutları:

```
n < s < m < l < x
```

| Model | Açıklama                     |
| ----- | ---------------------------- |
| n     | çok hızlı ama düşük doğruluk |
| s     | hızlı ve iyi denge           |
| m     | iyi doğruluk                 |
| l     | ağır                         |
| x     | en ağır                      |

Drone görüntüleri için genelde:

```
yolov8s
veya
yolov8m
```

önerilir.

---

# Not: Uzun terminal çıktısı için en iyi saklama yöntemi

Komutu çalıştırırken çıktıyı dosyaya kaydet:

```
python test_visdrone.py > log.txt
```

Sonra:
```
log.txt
```
dosyasından tüm çıktıyı görebilirsin.

---
