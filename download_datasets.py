"""Tải và giải nén bộ dữ liệu SLAKE và CharXiv từ GitHub Releases."""

import argparse
import os
import urllib.request
import zipfile

REPO = "thns219/VLM-Charts"
DEFAULT_TAG = "v1.0-datasets"
DATASETS = {
    "slake": (["slake_data.zip"], "slake_data"),
    "charxiv": (
        ["charxiv_part1.zip", "charxiv_part2.zip", "charxiv_part3.zip", "charxiv_part4.zip"],
        "charxiv_all_images",
    ),
}


def download_file(url: str, dest: str) -> None:
    """Tải file từ URL với hiển thị tiến trình đơn giản."""
    print(f"Đang tải: {url}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            print(f"\r  Tiến trình: {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải bộ dữ liệu SLAKE & CharXiv từ GitHub Releases.")
    parser.add_argument("--tag", default=DEFAULT_TAG, help=f"Tag Release trên GitHub (mặc định: {DEFAULT_TAG})")
    parser.add_argument(
        "--only",
        choices=["slake", "charxiv"],
        default=None,
        help="Chỉ tải 1 bộ dữ liệu cụ thể (bỏ trống để tải cả 2)",
    )
    parser.add_argument("--keep-zip", action="store_true", help="Giữ lại file .zip sau khi giải nén")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.abspath(__file__))
    keys = [args.only] if args.only else list(DATASETS.keys())

    for key in keys:
        zip_list, target_folder = DATASETS[key]
        for zip_name in zip_list:
            zip_path = os.path.join(root_dir, zip_name)
            url = f"https://github.com/{REPO}/releases/download/{args.tag}/{zip_name}"

            download_file(url, zip_path)
            print(f"Đang giải nén {zip_name} vào {target_folder}/ ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(root_dir)

            if not args.keep_zip and os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"Hoàn tất: {target_folder}/")


if __name__ == "__main__":
    main()
