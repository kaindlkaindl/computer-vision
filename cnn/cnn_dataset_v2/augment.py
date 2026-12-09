from pathlib import Path
import cv2


def transform_obb_line(line: str, flip_x: bool, flip_y: bool) -> str:
    parts = line.strip().split()
    if len(parts) < 9:
        return line.strip()

    cls_id = parts[0]
    coords = [float(v) for v in parts[1:9]]
    updated = []

    for i in range(0, 8, 2):
        x, y = coords[i], coords[i + 1]
        if flip_x:
            x = 1.0 - x
        if flip_y:
            y = 1.0 - y
        # Clamp to [0.0, 1.0] to avoid floating-point drift outside image bounds
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        updated.extend([f"{x:.6f}", f"{y:.6f}"])

    return f"{cls_id} " + " ".join(updated)


def quadruple_obb_dataset(train_images_dir: str, train_labels_dir: str) -> None:
    img_dir = Path(train_images_dir)
    lbl_dir = Path(train_labels_dir)

    variants = [
        ("lr", True, False, 1),          # Horizontal flip
        ("ud", False, True, 0),          # Vertical flip
        ("lr_ud", True, True, -1),       # Both horizontal and vertical flip
    ]

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    base_images = [
        p for p in sorted(img_dir.iterdir())
        if p.is_file()
        and p.suffix.lower() in image_exts
        and not any(p.stem.endswith(f"_{tag}") for tag, *_ in variants)
    ]

    for img_path in base_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        raw_lines = lbl_path.read_text(encoding="utf-8").splitlines() if lbl_path.exists() else []

        for tag, flip_x, flip_y, cv_flip_code in variants:
            out_stem = f"{img_path.stem}_{tag}"
            out_img_path = img_dir / f"{out_stem}{img_path.suffix}"
            out_lbl_path = lbl_dir / f"{out_stem}.txt"

            aug_img = img if cv_flip_code is None else cv2.flip(img, cv_flip_code)
            cv2.imwrite(str(out_img_path), aug_img)

            if raw_lines:
                aug_lines = [transform_obb_line(ln, flip_x, flip_y) for ln in raw_lines if ln.strip()]
                out_lbl_path.write_text("\n".join(aug_lines) + "\n", encoding="utf-8")
            elif lbl_path.exists():
                out_lbl_path.write_text("", encoding="utf-8")


if __name__ == "__main__":
    quadruple_obb_dataset(
        train_images_dir="images/train",
        train_labels_dir="labels/train",
    )