"""
Build data/fashion_mnist_0vs1.npz from the official Fashion-MNIST files (classes 0 = T-shirt/top, 1 = Trouser).

Download the four .gz files from http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/ into one folder, then:
    python prepare_fashion_mnist.py <folder with the .gz files> <output .npz>
The output keeps the original split: X_train/y_train from the 60k training set, X_test/y_test from the 10k test set,
as uint8 pixels (784 per image).
"""
import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np

CLASSES = (0, 1)
MD5 = {  # published in the Fashion-MNIST README
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}


def read_idx(path: Path, offset: int) -> np.ndarray:
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != MD5[path.name]:
        raise ValueError(f'{path.name}: MD5 does not match the published checksum')
    return np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=offset)


def load_split(folder: Path, prefix: str):
    images = read_idx(folder / f'{prefix}-images-idx3-ubyte.gz', 16).reshape(-1, 784)
    labels = read_idx(folder / f'{prefix}-labels-idx1-ubyte.gz', 8)
    keep = np.isin(labels, CLASSES)
    return images[keep], labels[keep].astype(np.int64)


if __name__ == '__main__':
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    X_train, y_train = load_split(folder, 'train')
    X_test, y_test = load_split(folder, 't10k')
    np.savez_compressed(out, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, classes=np.array(CLASSES))
    print(f'{out}: train {X_train.shape} {np.bincount(y_train)}, test {X_test.shape} {np.bincount(y_test)}')
