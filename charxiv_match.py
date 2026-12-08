# -*- coding: utf-8 -*-
"""charxiv_match.py — Re-export shim từ eval/charxiv_match.py.

Giữ tương thích cho các script chạy từ thư mục gốc (from charxiv_match import match_fixed)
trong khi đảm bảo chỉ có một nguồn mã nguồn duy nhất tại eval/charxiv_match.py.
"""

from eval.charxiv_match import (  # noqa: F401
    GREEK_MAP,
    NA,
    WORD_TO_NUM,
    _clean,
    match_fixed,
)

__all__ = ["GREEK_MAP", "NA", "WORD_TO_NUM", "_clean", "match_fixed"]
