import qrcode
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import random
from scipy import ndimage


def is_ascii_only(text: str) -> bool:
    return all(ord(c) < 128 for c in text)


def get_char_mask(text: str, size: tuple) -> np.ndarray:
    img = Image.new('L', size, 0)
    draw = ImageDraw.Draw(img)

    char_count = len(text)
    base_ratio = 0.62
    if char_count > 1:
        base_ratio = min(0.9, 0.45 * char_count) / char_count * 1.2

    font_size = int(min(size) * base_ratio)

    if is_ascii_only(text):
        font_paths = [
            '/Library/Fonts/JetBrainsMono-Bold.ttf',
            '/Library/Fonts/FiraCode-Bold.ttf',
            '/System/Library/Fonts/Monaco.ttf',
            '/System/Library/Fonts/Menlo.ttc',
        ]
    else:
        font_paths = [
            '/System/Library/Fonts/Supplemental/Songti.ttc',
            '/System/Library/Fonts/Supplemental/STHeiti Light.ttc',
            '/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc',
        ]

    font = None
    for fp in font_paths:
        try:
            font = ImageFont.truetype(fp, font_size)
            break
        except (IOError, OSError):
            continue

    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    max_width = size[0] * 0.85
    if text_width > max_width:
        scale = max_width / text_width
        font_size = int(font_size * scale)
        for fp in font_paths:
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except (IOError, OSError):
                continue
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

    x = (size[0] - text_width) // 2 - bbox[0]
    y = (size[1] - text_height) // 2 - bbox[1]

    draw.text((x, y), text, fill=255, font=font)

    return np.array(img) > 128


def is_finder_pattern(row, col, qr_size):
    if row < 8 and col < 8:
        return True
    if row < 8 and col >= qr_size - 8:
        return True
    if row >= qr_size - 8 and col < 8:
        return True
    return False


def is_finder_center(row, col, qr_size):
    centers = [(3, 3), (3, qr_size - 4), (qr_size - 4, 3)]
    for cr, cc in centers:
        if abs(row - cr) <= 1 and abs(col - cc) <= 1:
            return True
    return False


def is_finder_ring(row, col, qr_size):
    centers = [(3, 3), (3, qr_size - 4), (qr_size - 4, 3)]
    for cr, cc in centers:
        if abs(row - cr) == 2 and abs(col - cc) <= 2:
            return True
        if abs(col - cc) == 2 and abs(row - cr) <= 2:
            return True
    return False


def blend(c1, c2, t):
    return tuple(int(c1[i] * (1 - t) + c2[i] * t) for i in range(3))


def draw_gradient_dot(draw, cx, cy, r, color_center, color_edge, steps=3):
    for i in range(steps, 0, -1):
        t = i / steps
        r_cur = int(r * t)
        if r_cur < 1:
            continue
        color = blend(color_edge, color_center, (steps - i) / steps)
        draw.ellipse([cx - r_cur, cy - r_cur, cx + r_cur, cy + r_cur], fill=color)


def create_qrcode(
    content: str,
    output_path: str,
    char_overlay: str = None,
    version: int = 6,
    module_size: int = 14,
    border_modules: int = 3,
):
    random.seed(42)

    qr = qrcode.QRCode(
        version=version,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=1,
        border=0,
    )
    qr.add_data(content)
    qr.make(fit=True)

    qr_matrix = np.array(qr.get_matrix())
    qr_size = qr_matrix.shape[0]

    print(f"QR Version: {qr.version}, Size: {qr_size}x{qr_size}, ECC: H(30%)")

    total_modules = qr_size + 2 * border_modules
    img_size = total_modules * module_size

    bg_color = (18, 22, 30)
    img = Image.new('RGB', (img_size, img_size), bg_color)
    draw = ImageDraw.Draw(img)

    char_mask = None
    char_edge = None
    if char_overlay:
        char_mask = get_char_mask(char_overlay, (qr_size, qr_size))
        dilated = ndimage.binary_dilation(char_mask, iterations=2)
        char_edge = dilated & ~char_mask

    center = qr_size / 2
    max_dist = np.sqrt(2) * center

    color_dot_center = (95, 115, 145)
    color_dot_edge = (55, 70, 95)
    color_char_center = (200, 170, 110)
    color_char_edge = (160, 130, 80)
    color_edge_dot = (40, 50, 70)
    color_finder_center = (210, 180, 120)
    color_finder_ring = (70, 85, 110)

    for row in range(qr_size):
        for col in range(qr_size):
            x = (col + border_modules) * module_size
            y = (row + border_modules) * module_size
            cx = x + module_size // 2
            cy = y + module_size // 2

            in_char = char_mask is not None and char_mask[row, col]
            on_edge = char_edge is not None and char_edge[row, col]
            is_black = qr_matrix[row, col]
            is_finder = is_finder_pattern(row, col, qr_size)
            is_center = is_finder_center(row, col, qr_size)
            is_ring = is_finder_ring(row, col, qr_size)

            dist = np.sqrt((row - center) ** 2 + (col - center) ** 2)
            t = min(dist / max_dist, 1.0)

            size_vary = random.uniform(0.92, 1.0)
            base_r = module_size // 2 - 1

            if is_finder:
                if is_black:
                    if is_center:
                        r_f = int(module_size // 2 * 1.15)
                        draw_gradient_dot(draw, cx, cy, r_f, color_finder_center, blend(color_finder_center, bg_color, 0.4), 4)
                    elif is_ring:
                        draw_gradient_dot(draw, cx, cy, base_r, color_finder_ring, blend(color_finder_ring, bg_color, 0.3), 3)
                    else:
                        draw_gradient_dot(draw, cx, cy, base_r, color_dot_center, color_dot_edge, 3)
            elif in_char:
                r_char = int(base_r * 0.98)
                draw_gradient_dot(draw, cx, cy, r_char, color_char_center, color_char_edge, 4)
            elif on_edge:
                if is_black:
                    r_edge = int(base_r * size_vary * 1.02)
                    draw.ellipse([cx - r_edge, cy - r_edge, cx + r_edge, cy + r_edge], fill=color_edge_dot)
            else:
                if is_black:
                    brightness = 1.0 - t * 0.3
                    c_center = tuple(int(c * brightness) for c in color_dot_center)
                    c_edge = tuple(int(c * brightness) for c in color_dot_edge)
                    r = int(base_r * size_vary)
                    draw_gradient_dot(draw, cx, cy, r, c_center, c_edge, 3)

    img.save(output_path, 'PNG')
    print(f"Saved: {output_path}, Image size: {img_size}x{img_size}")
    return img


def main():
    create_qrcode(
        content="ZK is ZK",
        output_path="qr_avatar.png",
        char_overlay="ZK",
        version=6,
        module_size=14,
        border_modules=3,
    )


if __name__ == "__main__":
    main()
