"""Make the fixed MobileNetV3-Small INT8 CPU feature model from verified weights."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from jccbrain.vision.eye.unit_embedder import UnitEmbedder, model_input

SHA256 = 'b351032c06badda1a1857c47d19479f2a9626a005fd4315aa2fc7240b211b19f'
EMBEDDING = '/neck/Flatten_output_0'


class IconCalibration(CalibrationDataReader):
    def __init__(self, files):
        self.files = iter(files)

    def get_next(self):
        for file in self.files:
            image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                return {'input': model_input(image)}
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('icons', type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != SHA256:
        raise ValueError('MobileNetV3 权重校验失败')
    icons = sorted(args.icons.glob('*.png'))
    if not icons:
        raise ValueError('需要用当季官方图标校准 INT8 模型')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        shaped = Path(temp) / 'source.onnx'
        trimmed = Path(temp) / 'features.onnx'
        quantized = Path(temp) / 'features.int8.onnx'
        source = onnx.version_converter.convert_version(onnx.load(args.weights), 13)
        onnx.save(onnx.shape_inference.infer_shapes(source), shaped)
        onnx.utils.extract_model(shaped, trimmed, ['input'], [EMBEDDING])
        quantize_static(str(trimmed), str(quantized), IconCalibration(icons[:96]),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, per_channel=True)
        result = UnitEmbedder(quantized).extract(np.zeros((224, 224, 3), np.uint8))
        if result.size == 0 or not np.all(np.isfinite(result)):
            raise RuntimeError('量化后的特征模型未通过 CPU 测试')
        args.output.write_bytes(quantized.read_bytes())
    print(f'{args.output} ({args.output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
