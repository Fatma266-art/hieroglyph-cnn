from src.data import *
from src.utils import *
from src.models.vgg16 import VGG16

set_seed()
loaders, classes = get_loaders(batch_size=32, size=64)
model = VGG16(len(classes))
hist = train(model, loaders, epochs=30, lr=1e-4, save_path="vgg16.pth")
print("test acc:", evaluate(model, loaders["test"])["acc"])
