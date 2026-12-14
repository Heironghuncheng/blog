"""Preview public metadata; --apply sends it to Workers AI, then rebuild with Hugo."""

import argparse
import html
import json
import math
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


DATA = Path(__file__).resolve().parents[1] / "data"
ORIGIN = "https://blog.hieros.me"


def posts_from_feed(feed):
    posts = {}
    for item in ET.fromstring(feed).findall("channel/item"):
        url = item.findtext("link", "")
        if url.startswith(ORIGIN + "/zh/posts/"):
            summary = html.unescape(item.findtext("description", ""))[:400]
            posts[url.removeprefix(ORIGIN)] = f"{item.findtext('title')}: {summary}"
    if not posts:
        raise ValueError("No published posts found in the Chinese RSS feed")
    return posts


def embed(texts):
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    if not re.fullmatch("[0-9a-f]{32}", account):
        raise ValueError("Invalid Cloudflare account ID")
    request = Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/baai/bge-m3",
        json.dumps({"text": texts}).encode(),
        {"Authorization": "Bearer " + os.environ["CLOUDFLARE_API_TOKEN"],
         "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    if not result["success"]:
        raise RuntimeError("Workers AI embedding request failed")
    return result["result"]["data"]


def build_index(posts, aliases):
    # Embed a finite bilingual vocabulary once. Visitors never send a query to the API.
    texts = [*posts.values(), *(f"{key} {words}" for key, words in aliases.items())]
    vectors = {}
    for key, row in zip([*posts, *aliases], embed(texts), strict=True):
        norm = math.hypot(*row)
        if not norm or not math.isfinite(norm):
            raise ValueError("Invalid embedding")
        vectors[key] = [v / norm for v in row]

    index = {}
    for path in posts:
        def closest(keys, limit):
            pairs = [(math.sumprod(vectors[path], vectors[key]), key)
                     for key in keys if key != path]
            return [key for score, key in sorted(pairs, reverse=True)[:limit] if score >= 0.6]

        index[path] = {"related": closest(posts, 3),
                       "keywords": " ".join(aliases[k] for k in closest(aliases, 2))}
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with urlopen(ORIGIN + "/zh/posts/index.xml", timeout=20) as response:
        posts = posts_from_feed(response.read())
    aliases = json.loads((DATA / "postaliases.json").read_text(encoding="utf-8"))
    print(f"{len(posts)} articles + {len(aliases)} search topics")
    if args.apply:
        index = build_index(posts, aliases)
        (DATA / "postvectors.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        print(*posts.values(), *aliases.values(), sep="\n")
