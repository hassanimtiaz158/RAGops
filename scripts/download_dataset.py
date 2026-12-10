"""Download the UBL Insurers policy wordings into a reproducible snapshot."""
import hashlib
import json
import pathlib
import re
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

BASE = "https://ublinsurers.com"
PAGE = BASE + "/media/policy-wordings"
RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

html = urllib.request.urlopen(PAGE, timeout=30).read().decode("utf-8", "ignore")

# Collect every link that points at a policy wording PDF (absolute or relative).
links = re.findall(r'href=["\']([^"\']+)["\']', html)
pdfs = sorted({l for l in links if re.search(r"policy-wordings/.*\.pdf$", l, re.I)})

# The page also renders the international air travel wording; if the anchor was
# not picked up, fall back to the known path.
known = {
    "Domestic-Air-Travel", "Home-Insurance", "Motor-Insurance",
    "Personal-Accident", "Policy-Wording-ScheduleEx", "International-Air-Travel",
}
if len(pdfs) < 6:
    extra = [f"/media/policy-wordings/International-Air-Travel-Policy-Wording.pdf"]
    for e in extra:
        if not any(p.endswith(e.split("/")[-1]) for p in pdfs):
            pdfs.append(e)

manifest = {"source": PAGE, "retrieved": __import__("datetime").date.today().isoformat(), "documents": []}
for link in pdfs:
    url = link if link.startswith("http") else BASE + link
    name = url.rsplit("/", 1)[-1]
    dest = RAW / name
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (assignment-ingest)"})
        data = urllib.request.urlopen(req, timeout=60).read()
        if not data.startswith(b"%PDF"):
            print("SKIP (not a pdf):", url, len(data))
            continue
        dest.write_bytes(data)
        manifest["documents"].append({
            "doc_id": name[: -len(".pdf")],
            "file": name,
            "url": url,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        })
        print("ok", name, len(data))
    except Exception as exc:  # noqa: BLE001
        print("FAIL", url, exc)

(RAW.parent / "snapshot.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("documents:", len(manifest["documents"]))
