"""
汉字全息资源应用系统 - 字形图片下载脚本
从 https://qxk.bnu.edu.cn 下载历代字形图片
结果保存到 data/images/rec/train/{ord(ch)}/ 子文件夹中
"""
import json
import os
import sys
import re
import time
import requests
from pathlib import Path
from urllib.parse import urlparse, unquote
from playwright.sync_api import sync_playwright
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# 修复 Windows 控制台 GBK 编码问题
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# 自动检测项目根目录（code/scripts/ → project/）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 输出目录（data/images/rec/train）
IMG_DIR = PROJECT_ROOT / "data" / "images" / "rec" / "train"

# 字符映射文件
CHAR_MAP_FILE = Path(__file__).resolve().parent / "rec_train_char_map.json"

# 每个字符每种类型最多下载数量
MAX_PER_TYPE = 3

# 图片筛选关键词
FILTER_URL_KEYWORDS = ["swjz", "pic"]
FILTER_ID_KEYWORDS = ["cwz", "qlwz", "sjwz"]

# 基础详情页 URL
BASE_URL = "https://qxk.bnu.edu.cn/#/dzLidaiDetail/a569f8c7-9281-4426-a988-442441b84517/%E6%B1%89/22d3af76-1ffe-46da-8c28-40e7dfe6b8d2/0"

# 请求超时设置
PAGE_LOAD_TIMEOUT = 30000  # 毫秒
SEARCH_WAIT = 3000         # 搜索后等待毫秒
DOWNLOAD_TIMEOUT = 30      # 秒


def sanitize_filename(name: str) -> str:
    """清理文件名中的非法字符"""
    return re.sub(r'[\\/:*?"<>|]', '_', name)


def strip_thumbnail_suffix(url: str) -> str:
    """去掉图片 URL 中的缩略图后缀，获取原图地址"""
    return re.sub(r'!\d+(?:!\d+)?$', '', url)


def download_image(url: str, save_path: Path) -> bool:
    """下载单张图片"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://qxk.bnu.edu.cn/',
    }
    
    full_url = strip_thumbnail_suffix(url)
    try:
        resp = requests.get(full_url, headers=headers, timeout=DOWNLOAD_TIMEOUT)
        resp.raise_for_status()
        save_path.write_bytes(resp.content)
        return True
    except Exception:
        pass
    
    try:
        resp = requests.get(url, headers=headers, timeout=DOWNLOAD_TIMEOUT)
        resp.raise_for_status()
        save_path.write_bytes(resp.content)
        return True
    except Exception as e:
        print(f"  [下载失败] {url[:100]}... - {e}", flush=True)
        return False


def scrape_character(page, char: str, max_per_type: int = 5) -> list:
    """在已打开的页面上搜索指定汉字，提取图片信息。"""
    
    try:
        search_box = page.locator('input[type="text"]').nth(2)
        search_box.click()
        page.wait_for_timeout(300)
        
        search_box.fill('')
        page.wait_for_timeout(300)
        search_box.type(char, delay=100)
        page.wait_for_timeout(500)
        
        search_box.press('Enter')
        page.wait_for_timeout(SEARCH_WAIT)
        
    except Exception as e:
        print(f"  [搜索失败] {e}", flush=True)
        return []
    
    page.wait_for_timeout(2000)

    imgs_data = page.evaluate(f'''(kw) => {{
        const urlKeywords = kw.url;
        const idKeywords = kw.id;
        const imgs = document.querySelectorAll('img');
        const result = [];
        const seen = new Set();
        
        imgs.forEach(img => {{
            const src = img.src || '';
            if (seen.has(src)) return;
            
            let imgType = null;
            
            for (const kw of urlKeywords) {{
                if (src.includes(kw)) {{
                    imgType = kw;
                    break;
                }}
            }}
            if (!imgType) {{
                const imgId = img.id || '';
                for (const kw of idKeywords) {{
                    if (imgId.includes(kw)) {{
                        imgType = kw;
                        break;
                    }}
                }}
            }}
            
            if (!imgType) return;
            
            seen.add(src);
            result.push({{
                src: src,
                type: imgType,
                beming: img.getAttribute('beming') || '',
                data_original: img.getAttribute('data-original') || '',
                cropleft: img.getAttribute('cropleft') || img.getAttribute('cropx') || '',
                croptop: img.getAttribute('croptop') || img.getAttribute('cropy') || '',
                cropwidth: img.getAttribute('cropwidth') || '',
                cropheight: img.getAttribute('cropheight') || '',
            }});
        }});
        return result;
    }}''', {'url': FILTER_URL_KEYWORDS, 'id': FILTER_ID_KEYWORDS})
    
    from collections import OrderedDict
    groups = OrderedDict()
    for img in imgs_data:
        t = img.get('type', '')
        if t not in groups:
            groups[t] = []
        if len(groups[t]) < max_per_type:
            groups[t].append(img)
    
    result = []
    for imgs in groups.values():
        result.extend(imgs)
    return result


def main():
    # 读取字符映射
    with open(CHAR_MAP_FILE, "r", encoding="utf-8") as f:
        char_map = json.load(f)
    
    characters = [(folder_name, char) for folder_name, char in char_map.items()]
    
    print("=" * 60, flush=True)
    print("汉字全息资源应用系统 - 字形图片下载器", flush=True)
    if FILTER_URL_KEYWORDS:
        print(f"  url 关键词: {FILTER_URL_KEYWORDS}", flush=True)
    if FILTER_ID_KEYWORDS:
        print(f"  id 关键词: {FILTER_ID_KEYWORDS}", flush=True)
    print(f"待处理字符数: {len(characters)}", flush=True)
    print(f"每种类型最多: {MAX_PER_TYPE} 张", flush=True)
    print(f"输出目录: {IMG_DIR}", flush=True)
    print("=" * 60, flush=True)
    
    total_downloaded = 0
    total_skipped = 0
    
    with sync_playwright() as p:
        print("\n[1/3] 启动浏览器...", flush=True)
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        
        print(f"[2/3] 加载详情页...", flush=True)
        try:
            page.goto(BASE_URL, timeout=PAGE_LOAD_TIMEOUT, wait_until='networkidle')
            page.wait_for_timeout(5000)
            print(f"  页面标题: {page.title()}", flush=True)
        except Exception as e:
            print(f"  [页面加载失败] {e}", flush=True)
            browser.close()
            return
        
        pbar = tqdm(characters, desc="[3/3] 处理字符", unit="字")
        for folder_name, char in pbar:
            pbar.set_postfix_str(f"当前: {char}")
            
            char_dir = IMG_DIR / folder_name
            char_dir.mkdir(parents=True, exist_ok=True)
            
            imgs = scrape_character(page, char, MAX_PER_TYPE)
            
            if not imgs:
                total_skipped += 1
                continue
            
            # 先准备好所有下载任务（文件名、路径等）
            download_tasks = []
            type_counter = {}
            
            for img in imgs:
                src = img['src']
                beming = img['beming'] or 'unknown'
                img_type = img.get('type', 'unknown')
                
                parsed = urlparse(src)
                path_part = parsed.path
                ext = os.path.splitext(path_part)[1]
                if '!' in ext:
                    ext = ext.split('!')[0]
                if not ext:
                    ext = '.jpg'
                
                type_counter[img_type] = type_counter.get(img_type, 0) + 1
                type_seq = type_counter[img_type]
                
                url_hash = os.path.splitext(os.path.basename(path_part))[0].split('!')[0]
                safe_beming = sanitize_filename(beming)[:30]
                filename = f"{img_type}{type_seq:02d}_{safe_beming}_{url_hash}{ext}"
                filepath = char_dir / filename
                
                download_tasks.append((src, filepath))
            
            # 多线程并行下载当前字符的图片
            if download_tasks:
                with ThreadPoolExecutor(max_workers=min(len(download_tasks), 8)) as dl_executor:
                    dl_futures = {
                        dl_executor.submit(download_image, src, fp): fp
                        for src, fp in download_tasks
                    }
                    for dl_future in as_completed(dl_futures):
                        if dl_future.result():
                            success_count += 1
                        time.sleep(0.05)  # 轻微延迟避免请求过快
            
            total_downloaded += success_count
        
        browser.close()
        pbar.close()
    
    print(f"\n{'='*60}", flush=True)
    print(f"全部完成！", flush=True)
    print(f"  成功下载: {total_downloaded} 张", flush=True)
    print(f"  跳过的字符: {total_skipped} 个", flush=True)
    print(f"  输出目录: {IMG_DIR}", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == '__main__':
    main()
