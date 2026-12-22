"""Regenerate the bundled UI fallback with fontTools and NotoSansSC-VF.ttf 2.04."""

from pathlib import Path
import re
import sys


def main(source):
    from fontTools import subset
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    static = Path(__file__).resolve().parents[1] / "platform" / "static"
    font = TTFont(source, recalcTimestamp=False)
    names = font["name"]
    if names.getDebugName(1) != "Noto Sans SC" or not names.getDebugName(5).startswith("Version 2.04"):
        raise ValueError("Use Noto Sans SC 2.04 with the bundled OFL notice")
    chars = set()
    sources = [*static.glob("*.js"), *static.glob("*.html"), *static.parent.rglob("*.py")]
    for path in sources:
        chars.update(re.findall(r"[\u3000-\u303f\u3400-\u9fff\uff01-\uffef]", path.read_text(encoding="utf-8")))
    options = subset.Options()
    options.layout_features = []
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    options.hinting = False
    sub = subset.Subsetter(options=options)
    sub.populate(text="".join(sorted(chars)))
    sub.subset(font)
    instantiateVariableFont(font, {"wght": 400}, inplace=True)
    for key in (1, 3, 4, 6):
        font["name"].removeNames(nameID=key)
        font["name"].setName("ManaUI-SC-Regular" if key == 6 else "Mana UI SC", key, 3, 1, 1033)
    missing = chars.difference(map(chr, font.getBestCmap()))
    if missing:
        raise ValueError(f"Missing glyphs: {sorted(missing)}")
    font.flavor = "woff"
    font.save(static / "mana-ui-sc.woff")


if __name__ == "__main__":
    main(sys.argv[1])
