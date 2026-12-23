from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

from .common import CLASSES


def read_image(source):
    with Image.open(source) as im:
        im.load()
        if im.format not in {"JPEG", "PNG", "BMP", "TIFF"} or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Use a single-frame JPEG, PNG, BMP, or TIFF image")
        if im.mode not in {"L", "RGB", "RGBA", "P"}:
            raise ValueError("Export a windowed 8-bit CT image first; raw HU/16-bit/DICOM inputs are unsupported")
        return ImageOps.exif_transpose(im).convert("L").convert("RGB")


def transform(size=224, train=False):
    steps = [T.Resize((size, size), antialias=True)]
    if train:
        steps += [T.RandomAffine(degrees=5, translate=(.02, .02), scale=(.98, 1.02), fill=0)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])


class CTDataset(Dataset):
    def __init__(self, frame, size=224, train=False):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform(size, train)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return self.transform(read_image(row.path)), CLASSES.index(row["class"])
