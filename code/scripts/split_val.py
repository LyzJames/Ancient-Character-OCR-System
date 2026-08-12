"""
将 data/images/rec/train 中每个子文件夹的 5%（至少 1 张）图片分割到 data/images/rec/val。
- 子文件夹图片数 > 5：使用移动（move）
- 子文件夹图片数 <= 5：使用复制（copy）
"""
import os
import math
import shutil
import random
import threading
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# 自动检测项目根目录（code/scripts/ → project/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAIN_DIR = os.path.join(PROJECT_ROOT, 'data', 'images', 'rec', 'train')
VAL_DIR = os.path.join(PROJECT_ROOT, 'data', 'images', 'rec', 'val')
RATIO = 0.05  # 5%

random.seed(42)

# 确保 val 根目录存在
os.makedirs(VAL_DIR, exist_ok=True)

# 收集统计信息（线程安全）
total_move = 0
total_copy = 0
empty_folders = 0
stats_lock = threading.Lock()

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp', '.tiff')


def process_folder(folder_name: str) -> dict:
    """处理单个字符子文件夹，返回统计信息。"""
    train_subfolder = os.path.join(TRAIN_DIR, folder_name)
    if not os.path.isdir(train_subfolder):
        return {"status": "skip", "move": 0, "copy": 0, "empty": 0}

    images = [f for f in os.listdir(train_subfolder)
              if f.lower().endswith(IMAGE_EXTS)]

    if not images:
        return {"status": "empty", "move": 0, "copy": 0, "empty": 1, "name": folder_name}

    n_images = len(images)
    n_val = max(1, math.ceil(n_images * RATIO))
    use_move = n_images > 5

    # 随机选取（每个线程使用独立种子避免竞争）
    rng = random.Random(hash(folder_name) ^ 42)
    selected = rng.sample(images, n_val)

    val_subfolder = os.path.join(VAL_DIR, folder_name)
    os.makedirs(val_subfolder, exist_ok=True)

    move_count = 0
    copy_count = 0

    for img in selected:
        src = os.path.join(train_subfolder, img)
        dst = os.path.join(val_subfolder, img)

        if use_move:
            shutil.move(src, dst)
            move_count += 1
        else:
            shutil.copy2(src, dst)
            copy_count += 1

    return {
        "status": "ok",
        "move": move_count,
        "copy": copy_count,
        "empty": 0,
        "name": folder_name,
        "n_images": n_images,
        "n_val": n_val,
        "use_move": use_move
    }


# 收集所有子文件夹
folders = [f for f in sorted(os.listdir(TRAIN_DIR))
           if os.path.isdir(os.path.join(TRAIN_DIR, f))]

# 多线程并行处理
max_workers = min(os.cpu_count() or 4, len(folders) if folders else 1)
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    future_to_folder = {
        executor.submit(process_folder, fname): fname
        for fname in folders
    }

    with tqdm(total=len(folders), desc="划分 train/val", unit="文件夹") as pbar:
        for future in as_completed(future_to_folder):
            fname = future_to_folder[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"\n[错误] 处理 {fname} 时异常: {e}")
                pbar.update(1)
                continue

            with stats_lock:
                total_move += result["move"]
                total_copy += result["copy"]
                empty_folders += result["empty"]

            pbar.update(1)
            pbar.set_postfix_str(f"移动: {total_move} 复制: {total_copy}")

print(f"\n=== 完成 ===")
print(f"移动: {total_move} 张 | 复制: {total_copy} 张 | 空文件夹: {empty_folders} 个")
