"""Self-contained HTML reconstruction reports for review and archiving."""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from stem3d import __version__


def _data_uri(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _format_value(value: object) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "not available"
        return f"{value:.4g}"
    return str(value)


def write_html_report(
    path: Path,
    *,
    title: str,
    inputs: Sequence[Path],
    params: Mapping[str, object],
    metrics: Mapping[str, object],
    preview_image: Path | None = None,
    reconstruction_image: Path | None = None,
    manifest: Mapping[str, object] | None = None,
) -> Path:
    """Write a portable report with images embedded as base64 data URIs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preview_uri = _data_uri(preview_image)
    reconstruction_uri = _data_uri(reconstruction_image)
    parameter_rows = "".join(
        f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(_format_value(value))}</td></tr>"
        for key, value in sorted(params.items())
    )
    metric_rows = "".join(
        f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(_format_value(value))}</td></tr>"
        for key, value in metrics.items()
    )
    input_rows = "".join(f"<li>{html.escape(str(item))}</li>" for item in inputs)
    figures = []
    if preview_uri:
        figures.append(
            f'<figure><img src="{preview_uri}" alt="Matched observations in both input views">'
            "<figcaption>Matched two-view observations. Colours identify reconstructed traces.</figcaption></figure>"
        )
    if reconstruction_uri:
        figures.append(
            f'<figure><img src="{reconstruction_uri}" alt="Three-dimensional reconstruction">'
            "<figcaption>Orthographic three-dimensional reconstruction.</figcaption></figure>"
        )
    manifest_json = html.escape(
        json.dumps(dict(manifest or {}), indent=2, ensure_ascii=False, default=str)
    )
    generated = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#f5f7f9;--surface:#fff;--ink:#18212b;--muted:#596674;--line:#cbd3db;--accent:#1769aa;--ok:#19734b}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Arial,sans-serif}}
main{{max-width:1120px;margin:auto;padding:32px}} header{{border-bottom:3px solid var(--accent);padding-bottom:16px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:17px;margin:28px 0 10px}} .meta{{color:var(--muted)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}
section,figure{{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:16px;margin:0}}
table{{width:100%;border-collapse:collapse}} th,td{{padding:7px 8px;border-bottom:1px solid #e5e9ed;text-align:left;vertical-align:top}}
th{{width:54%;font-weight:600}} img{{display:block;width:100%;height:auto}} figcaption{{color:var(--muted);margin-top:8px}}
.notice{{border-left:4px solid var(--ok);padding:10px 12px;background:#edf7f2}} pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}}
@media print{{body{{background:#fff}} main{{padding:0}} section,figure{{break-inside:avoid}}}}
</style></head><body><main>
<header><h1>{html.escape(title)}</h1><div class="meta">Generated {html.escape(generated)} with STEM3D {html.escape(__version__)}</div></header>
<p class="notice"><strong>Interpretation:</strong> reprojection residuals are in-sample consistency diagnostics. They are not independent measurements of three-dimensional accuracy.</p>
<div class="grid"><section><h2>Evaluation</h2><table>{metric_rows}</table></section>
<section><h2>Run parameters</h2><table>{parameter_rows}</table></section></div>
<h2>Inputs</h2><section><ul>{input_rows}</ul></section>
<h2>Evidence</h2><div class="grid">{"".join(figures) or "<section>No render was available.</section>"}</div>
<details><summary>Machine-readable provenance</summary><pre>{manifest_json}</pre></details>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")
    return path


__all__ = ["write_html_report"]
