"""Shared SciencePlots style for SurfHazard / VWBT paper figures.

Usage:
    from plot_style import use_science_style, FIG_DPI
    use_science_style()
"""
from __future__ import annotations

import re
from typing import Any

FIG_DPI = 300
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")

# Populated by use_science_style()
LAST_STYLE_INFO: dict[str, Any] = {}
_CJK_PATCHED = False


def _pick_cjk_font() -> str | None:
    """Prefer a system CJK font so any residual Chinese glyphs render."""
    from matplotlib import font_manager as fm

    preferred = (
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "KaiTi",
        "FangSong",
    )
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return None


def cjk_fontproperties():
    """FontProperties for explicit Chinese labels (optional)."""
    from matplotlib.font_manager import FontProperties

    name = LAST_STYLE_INFO.get("cjk_font") or _pick_cjk_font()
    if not name:
        return FontProperties(family="serif")
    return FontProperties(family=name)


def _apply_cjk_to_figure(fig) -> None:
    """Before save: any Text containing CJK switches to the registered CJK font."""
    cjk = LAST_STYLE_INFO.get("cjk_font")
    if not cjk:
        return
    from matplotlib.font_manager import FontProperties

    fp = FontProperties(family=cjk)
    for ax in fig.get_axes():
        artists = [ax.title, ax.xaxis.label, ax.yaxis.label]
        artists.extend(ax.texts)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            artists.append(t)
        leg = ax.get_legend()
        if leg is not None:
            artists.extend(leg.get_texts())
        for artist in artists:
            if artist is None:
                continue
            try:
                s = artist.get_text()
            except Exception:
                continue
            if isinstance(s, str) and _CJK_RE.search(s):
                artist.set_fontproperties(fp)
    # figure-level artists (suptitle, etc.)
    for artist in getattr(fig, "texts", []) or []:
        try:
            s = artist.get_text()
        except Exception:
            continue
        if isinstance(s, str) and _CJK_RE.search(s):
            artist.set_fontproperties(fp)
    if fig._suptitle is not None:
        s = fig._suptitle.get_text()
        if isinstance(s, str) and _CJK_RE.search(s):
            fig._suptitle.set_fontproperties(fp)


def _patch_savefig_for_cjk() -> None:
    global _CJK_PATCHED
    if _CJK_PATCHED:
        return
    from matplotlib.figure import Figure

    _orig = Figure.savefig

    def _savefig(self, *args, **kwargs):
        _apply_cjk_to_figure(self)
        return _orig(self, *args, **kwargs)

    Figure.savefig = _savefig  # type: ignore[method-assign]
    _CJK_PATCHED = True


def use_science_style(*, force: bool = False) -> dict[str, Any]:
    """Apply SciencePlots 'science'+'no-latex', Times New Roman, CJK fallback.

    Always sets text.usetex=False so rendering works without a LaTeX toolchain.
    Safe to call multiple times; subsequent calls are no-ops unless force=True.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if LAST_STYLE_INFO.get("applied") and not force:
        return dict(LAST_STYLE_INFO)

    import scienceplots  # noqa: F401  # registers styles

    usetex = False
    styles = ["science", "no-latex"]
    plt.style.use(styles)

    cjk = _pick_cjk_font()
    serif_list = ["Times New Roman", "Times", "DejaVu Serif"]
    if cjk:
        serif_list.append(cjk)

    mpl.rcParams.update(
        {
            "text.usetex": usetex,
            "font.family": "serif",
            "font.serif": serif_list,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": FIG_DPI,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 11,
            "font.size": 9,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    if cjk:
        from matplotlib import font_manager as fm

        try:
            path = fm.findfont(fm.FontProperties(family=cjk), fallback_to_default=False)
            fm.fontManager.addfont(path)
        except Exception:
            pass

    _patch_savefig_for_cjk()

    info = {
        "applied": True,
        "styles": styles,
        "usetex": usetex,
        "cjk_font": cjk,
        "serif": list(mpl.rcParams["font.serif"]),
        "dpi": FIG_DPI,
        "scienceplots_import": True,
    }
    LAST_STYLE_INFO.clear()
    LAST_STYLE_INFO.update(info)
    return dict(info)


def style_info_markdown() -> str:
    """One-line summary for regeneration reports."""
    info = LAST_STYLE_INFO or use_science_style()
    return (
        f"SciencePlots styles={info.get('styles')}, "
        f"usetex={info.get('usetex')}, "
        f"CJK={info.get('cjk_font')}, dpi={info.get('dpi')}"
    )
