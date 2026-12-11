"""Download the coffee-related Lightwheel assets (USD) through their public registry API, for a first look.

    python3 -I download_lw_coffee_assets.py OUT_DIR [--tries N] [--only TYPE:NAME,TYPE:NAME]
    e.g. --tries 40 --only fixtures:coffee_machine,fixtures:moka_pot   (other categories: registry/list, 393 on 2026-12-04)

Same calls as lightwheel_sdk 1.0.3. POST /floorplan/v1/registry/get-object returns one asset of a category together
with a signed zip URL, which is then downloaded and unpacked. No account was needed on 2026-12-03. The main endpoint
api.lightwheel.net answered 504 from this machine, so the script falls back to api-dev.lightwheel.net (the workaround
given in LW-BenchHub issue #31).

The licence of these assets is not published (the SDK docs only point to "the platform's license terms"), and some
are marked free=false. Keep them local for evaluation. manifest.json records the source, the free flag and the quality
level of every file, so a later choice can be checked against the licence.
"""
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ENDPOINTS = ['https://api.lightwheel.net', 'https://api-dev.lightwheel.net']
UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
      'Chrome/58.0.3029.110 Safari/537.3')                     # the user agent that lightwheel_sdk sends
CATEGORIES = [                                                # (registry type, registry name)
    ('fixtures', 'coffee_machine'),
    ('objects', 'mug'), ('objects', 'coffee_cup'), ('objects', 'cup'), ('objects', 'paper_cup'),
    ('objects', 'glass_cup'), ('objects', 'pitcher'), ('objects', 'jug'), ('objects', 'kettle_non_electric'),
    ('fixtures', 'electric_kettle'), ('objects', 'teapot'), ('objects', 'digital_scale'),
]
SOURCES = [['lightwheel'], ['lightwheel_aigc'], ['aigen_objs'], ['objaverse'], ['fixtures'], []]


def post(endpoint, path, data, timeout=40):
    req = urllib.request.Request(endpoint + path, data=json.dumps(data).encode(), method='POST',
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def pick_endpoint():
    for ep in ENDPOINTS:
        try:
            post(ep, '/floorplan/v1/registry/list', {}, timeout=20)
            return ep
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            print(f'{ep}: {e}')
    sys.exit('no endpoint answered')


def safe_extract(blob, dest):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for m in z.namelist():
            p = Path(m)
            if p.is_absolute() or '..' in p.parts:
                raise ValueError(f'unsafe path in zip: {m}')
        z.extractall(dest)
        return sorted({Path(m).parts[0] for m in z.namelist() if Path(m).parts})


def main():
    out = Path(sys.argv[1]).resolve()
    tries = int(sys.argv[sys.argv.index('--tries') + 1]) if '--tries' in sys.argv else 3
    # get-object returns a random asset of the category, already known ones are skipped, so more tries find more
    cats = ([tuple(c.split(':', 1)) for c in sys.argv[sys.argv.index('--only') + 1].split(',')]
            if '--only' in sys.argv else CATEGORIES)
    out.mkdir(parents=True, exist_ok=True)
    ep = pick_endpoint()
    print('endpoint', ep)
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    seen = {m['fileVersionId'] for m in manifest}
    for rtype, name in cats:
        for src in SOURCES:
            for _ in range(tries):
                q = {'file_type': 1, 'registry_type': rtype, 'eq': [], 'contain': [], 'registry_name': [name]}
                if src:
                    q['source'] = src
                try:
                    res = post(ep, '/floorplan/v1/registry/get-object', q)
                except urllib.error.HTTPError as e:
                    if e.code in (400, 404, 500):
                        break                                 # nothing of this category from this source
                    raise
                vid = res.get('fileVersionId')
                if not res.get('fileUrl') or vid in seen:
                    continue
                req = urllib.request.Request(res['fileUrl'], headers={'User-Agent': UA})
                with urllib.request.urlopen(req, timeout=300) as r:
                    blob = r.read()
                tops = safe_extract(blob, out / name)
                usd = [str(p.relative_to(out)) for t in tops for p in (out / name / t).glob('*.usd*')]
                seen.add(vid)
                manifest.append({
                    'registry': name, 'registry_type': rtype, 'source': res.get('source'),
                    'asset': res.get('assetName'), 'file': res.get('fileName'), 'fileVersionId': vid,
                    'free': res.get('free'), 'quality': res.get('qualityLevel'), 'zip_kB': len(blob) // 1024,
                    'folders': tops, 'usd': usd, 'endpoint': ep,
                    'property': res.get('property'), 'downloaded': time.strftime('%Y-%m-%d %H:%M'),
                })
                print(f"{name:20s} {str(res.get('source')):16s} {res.get('fileName')!s:28s} free={res.get('free')} "
                      f"{res.get('qualityLevel')} {len(blob) // 1024} kB {usd}")
                manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f'{len(manifest)} assets in {manifest_path}')


if __name__ == '__main__':
    main()
