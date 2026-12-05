"""Image preparation, serial FP32 sampling and the nine error statistics."""
import io

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def standardize_image(image):
    """Exactly the existing centre-crop/JPEG95 view, before either AE pass."""
    width, height = image.size
    if min(width, height) < 256:
        raise ValueError(f'固定名单含短边不足256图片：{image.size}')
    left, top = (width-256)//2, (height-256)//2
    buffer = io.BytesIO()
    image.crop((left, top, left+256, top+256)).save(
        buffer, format='JPEG', quality=95, subsampling=2, optimize=False, progressive=False)
    buffer.seek(0)
    with Image.open(buffer) as reopened:
        return reopened.convert('RGB')


def image_tensor(image, device):
    values = np.array(image.convert('RGB'), dtype=np.uint8, copy=True)
    return torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0).to(
        device=device, dtype=torch.float32).div_(255)


@torch.inference_mode()
def reconstruct_float(value, ae, generator):
    """Input/output BCHW [0,1]; second call accepts the first float tensor."""
    height, width = value.shape[-2:]
    right, bottom = (-width) % 8, (-height) % 8
    encoded_input = value * 2 - 1
    if right or bottom:
        encoded_input = F.pad(encoded_input, (0, right, 0, bottom), mode='replicate')
    latent = ae.encode(encoded_input).latent_dist.sample(generator=generator)
    reconstructed = ae.decode(latent, return_dict=False)[0]
    if reconstructed.shape[-2:] != encoded_input.shape[-2:]:
        raise RuntimeError('重建尺寸与补边输入不一致。')
    result = (reconstructed[:, :, :height, :width] / 2 + 0.5).clamp(0, 1)
    if not torch.isfinite(result).all().item():
        raise ArithmeticError('SD2浮点重建出现非有限值。')
    return result, (right, bottom)


@torch.inference_mode()
def normalized_vgg(metric, value):
    import lpips
    scaled = metric.scaling_layer(value * 2 - 1)
    return lpips.normalize_tensor(metric.net.slice2(metric.net.slice1(scaled)))


@torch.inference_mode()
def error_map(metric, first_features, second_features):
    return metric.lins[1]((first_features-second_features).square())[0, 0].to(
        device='cpu', dtype=torch.float32)


def crop_error_regions(distance):
    values = distance.detach().cpu().numpy() if torch.is_tensor(distance) else np.asarray(distance)
    height, width = values.shape
    if min(height, width) < 32:
        raise ValueError(f'误差图不足32像素：{values.shape}')
    ys = np.rint(np.linspace(0, height-32, 6)).astype(int)
    xs = np.rint(np.linspace(0, width-32, 8)).astype(int)
    return np.stack([values[y:y+32, x:x+32] for y in ys for x in xs])[:, None].astype(np.float32)


def distribution_features(patches, full_score):
    """Exactly round16/18 nine-statistic definition for a single image."""
    regions = np.asarray(patches, dtype=np.float64).reshape(48, -1)
    pixels = regions.reshape(-1)
    return np.asarray([-float(full_score), pixels.mean(), pixels.std(),
                       *np.quantile(pixels, [.05, .25, .50, .75, .95]),
                       regions.mean(axis=1).std()], dtype=np.float32)
