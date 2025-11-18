import torch

print(f"current choosing device {torch.cuda.is_available()}")
print(f"current choosing device {torch.cuda.device_count()}")
print(f"current choosing device {torch.cuda.get_device_name(0)}")
print(f"current choosing device {torch.cuda.current_device()}")