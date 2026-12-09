import argparse, hashlib, json, re, subprocess, sys, time

IDS = [1342, 84, 11, 1661, 2701, 98, 174, 345, 76, 74, 1260, 768, 1400, 46, 120, 43, 35, 36, 5200, 2600,
       1184, 158, 161, 105, 121, 141, 219, 244, 2852, 1952, 160, 514, 16, 55, 1232, 829, 996, 1497, 2591, 1727,
       6130, 2554, 28054, 1399, 135, 1257, 25344, 215, 910, 1155, 205, 236, 1998, 408, 23, 2814, 4217, 3207, 4300, 2148,
       1080, 2542, 64317, 3600, 8800, 1513, 1322, 2097, 113, 730]
START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n")
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK")


def fetch(i):
    url = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
    return subprocess.run(["curl", "-sfL", "-m", "60", "-A", "corpus-builder/1.0", url], capture_output=True, check=True).stdout.decode("utf-8-sig", errors="replace")


def clean(raw):
    head = raw[:5000]
    title = re.search(r"^Title:\s*(.+)$", head, re.M)
    author = re.search(r"^Author:\s*(.+)$", head, re.M)
    lang = re.search(r"^Language:\s*(.+)$", head, re.M)
    s, e = START.search(raw), END.search(raw)
    if not (s and e and lang and lang.group(1).strip().lower().startswith("english")):
        return None
    body = re.sub(r"\r\n?", "\n", raw[s.end():e.start()]).strip()
    return (title.group(1).strip() if title else "", author.group(1).strip() if author else ""), body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="corpus_public.jsonl")
    p.add_argument("--manifest", default="corpus_public_manifest.json")
    p.add_argument("--books", type=int, default=60)
    p.add_argument("--max-chars", type=int, default=120000)
    p.add_argument("--delay", type=float, default=2.0)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--min-tokens", type=int, default=1050000)
    a = p.parse_args()
    rows, man = [], []
    for i in IDS:
        if len(rows) == a.books:
            break
        try:
            got = clean(fetch(i))
        except Exception as ex:
            print(f"skip {i}: {ex}", file=sys.stderr)
            got = None
        time.sleep(a.delay)
        if got is None:
            continue
        (title, author), body = got
        text = body[: a.max_chars]
        rows.append({"id": f"pg{i}", "title": title, "author": author, "text": text})
        man.append({"gutenberg_id": i, "title": title, "author": author, "chars": len(text), "md5": hashlib.md5(text.encode()).hexdigest()})
        print(f"{len(rows):3d} pg{i} {title[:60]} ({len(text)} chars)", file=sys.stderr)
    if len(rows) < a.books:
        raise SystemExit(f"only {len(rows)} books fetched, need {a.books}")
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    data = open(a.out, "rb").read()
    info = {"source": "Project Gutenberg (public domain in the US), headers and licence footers stripped",
            "books": len(rows), "max_chars_per_book": a.max_chars, "corpus_bytes": len(data),
            "corpus_md5": hashlib.md5(data).hexdigest(), "items": man}
    if a.tokenizer:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.tokenizer)
        info["qwen4_tokens"] = len(tk.encode("\n".join(r["text"] for r in rows)))
        if info["qwen4_tokens"] < a.min_tokens:
            raise SystemExit(f"{info['qwen4_tokens']} tokens, need {a.min_tokens}")
    json.dump(info, open(a.manifest, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != "items"}))


if __name__ == "__main__":
    main()
