import torch

print("CUDA kullanılabilir mi?:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU sayısı:", torch.cuda.device_count())
    print("GPU adı:", torch.cuda.get_device_name(0))
    print("CUDA sürümü:", torch.version.cuda)
else:
    print("CUDA aktif değil, CPU kullanılacak.")
