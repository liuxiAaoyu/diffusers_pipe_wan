
from PIL import Image, ImageOps
import numpy as np
import torch

def process_refimg(pil_images, target_height=480, target_width=832):
    """
    Processes a list of PIL images by composing them onto a canvas.
    This function is adapted from the original MagRef inference script.
    """
    # 1. Create a white canvas and an empty mask
    canvas = Image.new("RGB", (target_width, target_height), (255, 255, 255))
    mask_np = np.zeros((target_height, target_width), dtype=np.uint8)

    if target_width == 832 and target_height == 480:
        # Horizontal composition: divide into three blocks (left, center, right)
        block_widths = [277, 278, 277]
        blocks = [(sum(block_widths[:i]), sum(block_widths[:i+1])) for i in range(3)]

        # If only one image, use center block; otherwise use the first three images
        indices = [1] if len(pil_images) == 1 else list(range(len(pil_images[:3])))
        for img_i, block_i in enumerate(indices):
            pil_img = pil_images[img_i]
            block_w = block_widths[block_i]
            x_start, x_end = blocks[block_i]
            resized_img, resized_mask = resize_and_pad(pil_img, target_height=target_height, target_width=block_w)
            img_pil = Image.fromarray(resized_img.numpy().transpose(1, 2, 0))
            mask_np[:, x_start:x_end] = resized_mask.numpy()
            canvas.paste(img_pil, (x_start, 0))

    # 2. Convert the composed image to tensor and return it with its mask
    np_img = np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1)  # (C, H, W)
    out_tensor = torch.from_numpy(np_img)
    mask_tensor = torch.from_numpy(mask_np)

    # 3. Downsample the mask (stride=8)
    def downsample_mask(mask_np, factor=8):
        h, w = mask_np.shape
        new_h, new_w = h // factor, w // factor
        downsampled = np.zeros((new_h, new_w), dtype=np.uint8)
        for i in range(new_h):
            for j in range(new_w):
                patch = mask_np[i*factor:(i+1)*factor, j*factor:(j+1)*factor]
                if patch.any():
                    downsampled[i, j] = 1
        return torch.from_numpy(downsampled)

    latent_mask_tensor = downsample_mask(mask_np)

    out_pil = Image.fromarray(out_tensor.permute(1, 2, 0).numpy())

    return out_pil, latent_mask_tensor

def resize_and_pad(pil_img: Image.Image, target_height: int, target_width: int):
    """
    Resize the image while preserving aspect ratio, then center-pad with white background.
    Returns both the padded image and a binary mask indicating valid (non-padded) regions.
    This function is adapted from the original MagRef inference script.

    Returns:
        - torch.Tensor (uint8): image tensor of shape (3, H, W)
        - torch.Tensor (uint8): mask tensor of shape (H, W), where 1 denotes valid content and 0 denotes padding
    """

    if pil_img.mode == 'RGBA':
        # Convert transparent background to white using the alpha channel as a mask
        background = Image.new("RGB", pil_img.size, (255, 255, 255))
        background.paste(pil_img, mask=pil_img.split()[3])
        img = background
    else:
        img = pil_img.convert("RGB")

    # Resize while preserving aspect ratio
    img_ratio = img.width / img.height
    target_ratio = target_width / target_height

    if img_ratio > target_ratio:
        new_w = target_width
        new_h = int(new_w / img_ratio)
    else:
        new_h = target_height
        new_w = int(new_h * img_ratio)

    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Compute padding dimensions
    pad_w = target_width - new_w
    pad_h = target_height - new_h
    padding = (
        pad_w // 2,
        pad_h // 2,
        pad_w - pad_w // 2,
        pad_h - pad_h // 2,
    )

    # Apply padding to both image and mask
    img = ImageOps.expand(img, padding, fill=(255, 255, 255)) # pad with white
    mask = Image.new("L", (new_w, new_h), color=1)  # valid region = 1
    mask = ImageOps.expand(mask, padding, fill=0)   # padded region = 0

    # Convert to tensors
    np_img = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)  # (3, H, W)
    np_mask = np.asarray(mask, dtype=np.uint8)  # (H, W)

    return torch.from_numpy(np_img), torch.from_numpy(np_mask)
