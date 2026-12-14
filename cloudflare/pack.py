"""Package only public About thumbnails. No network, credentials or deployment."""

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo


class Thumbnails(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        src = dict(attrs).get("src", "")
        if tag == "img" and src.startswith("/thumbs/"):
            self.paths.add(src)


def collect(site):
    paths = set()
    for lang in ("zh", "en"):
        page = Thumbnails()
        page.feed((site / lang / "about/index.html").read_text(encoding="utf-8"))
        page.close()
        if not page.paths:
            raise ValueError(f"No local thumbnails on {lang}/about; build without CDN")
        paths.update(page.paths)

    files = {}
    for url in sorted(paths):
        match = re.fullmatch(r"/thumbs/(papers|notes)/[\w-]+\.([a-f0-9]{64})\.webp", url)
        if not match:
            raise ValueError(f"Unexpected thumbnail path: {url}")
        path = site / url[1:]
        if path.resolve(strict=True) != path:
            raise ValueError(f"Linked thumbnail: {url}")
        data = path.read_bytes()
        if data[:4] != b"RIFF" or data[8:12] != b"WEBP" or hashlib.sha256(data).hexdigest() != match[2]:
            raise ValueError(f"Invalid thumbnail or fingerprint: {url}")
        files[url] = data
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="Fresh Hugo build without CDN")
    parser.add_argument("output", type=Path, help="Output directory outside the build")
    parser.add_argument("--origin", default="https://thumbs.invalid", help="Verified Pages HTTPS origin")
    args = parser.parse_args()
    if not re.fullmatch(r"https://[a-z0-9-]+\.pages\.dev|https://thumbs\.invalid", args.origin):
        parser.error("Expected the HTTPS origin of a Pages project, without a trailing slash")
    site = args.site.resolve()
    if args.output.resolve().is_relative_to(site):
        parser.error("Keep the archive and configuration outside the published site")

    files = collect(site)
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output / "blog-thumbnails.zip", "w") as archive:
        for url, data in files.items():
            archive.writestr(ZipInfo(url[1:]), data)
        archive.writestr(ZipInfo("404.html"), "<!doctype html><title>Not found</title>404")
        archive.writestr(ZipInfo("_headers"), (
            "/*\n  X-Content-Type-Options: nosniff\n  X-Robots-Tag: noindex\n"
            "/thumbs/*\n  Cache-Control: public, max-age=31536000, immutable\n"
        ))
    config = {"params": {"thumbnailCDN": {"origin": args.origin, "files": list(files)}}}
    (args.output / "thumbnails.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"{len(files)} thumbnails, {sum(map(len, files.values()))} bytes; CDN: {args.origin}")


if __name__ == "__main__":
    main()
