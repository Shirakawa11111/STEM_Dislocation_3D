"""Self-contained, offline HTML packaging for the recorded workflow viewer."""

from html import escape
from html.parser import HTMLParser

from stem3d.resources import TEMPLATES

VENDOR = TEMPLATES / "vendor"
SCRIPTS = {
    "https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js": "three.min.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js": "OrbitControls.js",
    "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js": "d3.min.js",
}


class _InlineScripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.parts = []
        self.skip_end = False

    def handle_starttag(self, tag, attrs):
        src = dict(attrs).get("src")
        if tag == "script" and src:
            if src not in SCRIPTS:
                raise ValueError(f"Unregistered report dependency: {src}")
            self.parts.append(
                "<script>"
                + (VENDOR / SCRIPTS[src]).read_text(encoding="utf-8")
                + "</script>"
            )
            self.skip_end = True
        else:
            attributes = dict(attrs)
            if "data-tooltip" in attributes and "title" not in attributes:
                attrs = [*attrs, ("title", attributes["data-tooltip"])]
                encoded = "".join(
                    f' {key}="{escape(value, quote=True)}"'
                    if value is not None
                    else f" {key}"
                    for key, value in attrs
                )
                self.parts.append(f"<{tag}{encoded}>")
            else:
                self.parts.append(self.get_starttag_text())

    def handle_startendtag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag == "script" and self.skip_end:
            self.skip_end = False
        else:
            self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        self.parts.append(data)

    def handle_entityref(self, name):
        self.parts.append(f"&{name};")

    def handle_charref(self, name):
        self.parts.append(f"&#{name};")

    def handle_comment(self, data):
        self.parts.append(f"<!--{data}-->")


def standalone_document(fragment):
    parser = _InlineScripts()
    parser.feed(fragment)
    css = (TEMPLATES / "mo_workflow_standalone.css").read_text(encoding="utf-8")
    icons = (VENDOR / "lucide.min.js").read_text(encoding="utf-8")
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Mo single-crystal reconstruction workflow</title><style>'
        + css
        + "</style></head><body><script>"
        + icons
        + "</script>"
        + "".join(parser.parts)
        + "</body></html>\n"
    )
