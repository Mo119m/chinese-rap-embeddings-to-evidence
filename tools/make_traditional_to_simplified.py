#!/usr/bin/env python3
"""Write src/traditional_to_simplified.json: one simplified character for every traditional one that is safe to convert.

Source: the character conversion built into Windows (LCMapStringEx, LCMAP_SIMPLIFIED_CHINESE), which is one to one,
plus everyday variants that it leaves out or maps to another variant (EXTRA). A pair is kept only if the simplified form is the commoner of the two in the
corpus, which removes the few pairs that would turn an ordinary simplified character into a rare variant.
Needs Windows and the private corpus; the table itself holds single characters only and is committed.

    python tools/make_traditional_to_simplified.py --private-root <root>
"""
import argparse
import collections
import csv
import ctypes
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRA = {"乾": "干", "後": "后", "於": "于", "麼": "么", "麽": "么", "爲": "为", "衆": "众", "啓": "启", "羣": "群", "牀": "床",
         "綫": "线", "鷄": "鸡", "峯": "峰", "嚐": "尝", "慾": "欲", "昇": "升", "鍾": "钟", "徵": "征", "菸": "烟", "摺": "折",
         "囉": "啰", "徬": "彷",
         **{x[0]: x[1] for x in (
             "説说 顔颜 録录 絶绝 産产 緑绿 閲阅 鋭锐 鈎钩 粧妆 麪面 舖铺 駡骂 衞卫 滙汇 閙闹 綉绣 鑑鉴 夥伙 蹟迹 屍尸 敍叙 藴蕴 "
             "醖酝 寳宝 塲场 搵揾 燻熏 劵券 貯贮 諗谂 鉢钵 汚污 擡抬 讬托 冐冒 尅克 紮扎 牠它 瀨濑 饌馔 鉻铬 廻回 縂总 怱匆 崑昆 嬢娘 "
             "黒黑 挵弄").split()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--private-root", type=Path, required=True)
    args = parser.parse_args()
    count = collections.Counter()
    table = args.private_root / "work" / "private-cleaned-corpus-v3" / "cleaned_lyric_chunks_v3.csv"
    for row in csv.DictReader(table.open(encoding="utf-8")):
        count.update(row["cleaned_text"])
    convert = ctypes.windll.kernel32.LCMapStringEx
    pairs = {}
    for low, high in ((0x3400, 0x4DC0), (0x4E00, 0xA000)):
        for code in range(low, high):
            buffer = ctypes.create_unicode_buffer(8)
            size = convert("zh-CN", 0x02000000, chr(code), 1, buffer, 8, None, None, 0)
            if size == 1 and buffer.value[:1] != chr(code):
                pairs[chr(code)] = buffer.value[:1]
    pairs.update(EXTRA)
    dropped = sum(count[t] > 0 and count[s] <= count[t] for t, s in pairs.items())
    pairs = {t: s for t, s in pairs.items() if not (count[t] > 0 and count[s] <= count[t])}
    pairs = {t: s for t, s in pairs.items() if s not in pairs}          # no chains
    out = ROOT / "src" / "traditional_to_simplified.json"
    out.write_bytes((json.dumps({"source": f"Windows LCMapStringEx (LCMAP_SIMPLIFIED_CHINESE), one to one, plus {len(EXTRA)} pairs; "
                                           "pairs whose simplified form is the rarer one in the corpus are left out",
                                 "pairs": pairs}, ensure_ascii=False, indent=0) + "\n").encode("utf-8"))
    print(f"{len(pairs):,} pairs written, {dropped} left out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
