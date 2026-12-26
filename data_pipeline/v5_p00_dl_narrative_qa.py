#!/usr/bin/env python3
"""
V5-200M Targeted Download & Gate-0 Audit for Chinese Narrative / Life / High-Quality QA:
  1. wangrui6/Zhihu-KOL (all 5 parquet shards)
  2. m-a-p/COIG-CQIA (COIG-CQIA-full.jsonl)
  3. BAAI/IndustryCorpus2 (chinese/high ONLY: literature_emotion[5], film_entertainment[3],
     tourism_geography[3], accommodation_catering_hotel[1], fire_safety_food_safety[1],
     medicine_health_psychology_traditional_chinese_medicine[4])
Then immediately audits token volume, contamination, hygiene, topic & story/dialogue rate.
"""
import os, re, json, random, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(".")
V5 = ROOT / "dataset/v5_200m_commonsense"
RAW_OUT = V5 / "00_raw_narrative_qa"
RAW_OUT.mkdir(parents=True, exist_ok=True)
TOKEN = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
API = HfApi(endpoint="https://hf-mirror.com", token=TOKEN)
TOK = Tokenizer.from_file(str(ROOT / "dataset/v4_pretrain_30b/tokenizer_v3_patched/tokenizer.json"))

def dl_one(args):
    repo, rfile, sub = args
    dest_dir = RAW_OUT / sub
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_p = dest_dir / Path(rfile).name
    if local_p.exists() and local_p.stat().st_size > 1024:
        return f"[CACHED] {sub}/{local_p.name} ({local_p.stat().st_size/1e6:.1f}MB)"
    p = hf_hub_download(repo_id=repo, filename=rfile, repo_type="dataset", local_dir=str(dest_dir), token=TOKEN)
    # Also ensure symlink/flat path or keep hf local_dir layout
    sz = Path(p).stat().st_size / 1e6
    return f"[OK] {sub}/{rfile} ({sz:.1f}MB)"

def main():
    t0 = time.time()
    tasks = []
    # 1. Zhihu-KOL
    z_info = API.dataset_info("wangrui6/Zhihu-KOL")
    for s in z_info.siblings:
        if s.rfilename.endswith(".parquet"):
            tasks.append(("wangrui6/Zhihu-KOL", s.rfilename, "zhihu_kol"))
    # 2. COIG-CQIA
    tasks.append(("m-a-p/COIG-CQIA", "COIG-CQIA-full.jsonl", "coig_cqia"))
    # 3. IndustryCorpus2 high-quality narrative + life commonsense
    ic_info = API.dataset_info("BAAI/IndustryCorpus2")
    wanted = {
        "literature_emotion": 5,
        "film_entertainment": 3,
        "tourism_geography": 3,
        "accommodation_catering_hotel": 1,
        "fire_safety_food_safety": 1,
        "medicine_health_psychology_traditional_chinese_medicine": 4,
    }
    by_cat = {k: [] for k in wanted}
    for s in sorted(ic_info.siblings, key=lambda x: x.rfilename):
        if "/chinese/high/" in s.rfilename and s.rfilename.endswith(".parquet"):
            cat = s.rfilename.split("/")[0]
            if cat in by_cat and len(by_cat[cat]) < wanted[cat]:
                by_cat[cat].append(s.rfilename)
    for cat, flist in by_cat.items():
        for rf in flist:
            tasks.append(("BAAI/IndustryCorpus2", rf, f"ic2_{cat}"))

    print(f"=== Downloading {len(tasks)} targeted narrative/life/QA files ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(dl_one, tasks):
            print(" ", res, flush=True)
    print(f"=== Download complete in {time.time()-t0:.1f}s ===\n", flush=True)

    # --- Immediate Gate-0 Audit on downloaded pools ---
    AD_RE = re.compile(r"(打开网易新闻|查看精彩图片|关注微信公众号|扫码关注|点击关注|小编特为|招聘.*员|<PHONE>|联系电话|微信号|爱卡汽车|参数\|询价)")
    SEO_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
    STORY_RE = re.compile(r"(小说|故事|主人公|说道|笑道|问道|心里想|回忆|童年|父亲|母亲|村庄|微笑|叹了口气)")
    rng = random.Random(42)

    for sub in sorted(RAW_OUT.iterdir()):
        if not sub.is_dir():
            continue
        pqs = sorted(sub.rglob("*.parquet"))
        jsons = sorted(sub.rglob("*.jsonl"))
        texts = []
        tot_rows = 0
        if pqs:
            for fp in pqs:
                tot_rows += pq.ParquetFile(fp).metadata.num_rows
            pf = pq.ParquetFile(pqs[0])
            cols = pf.schema_arrow.names
            tbl = pf.read_row_group(0)
            n = tbl.num_rows
            idxs = rng.sample(range(n), min(300, n))
            if "INSTRUCTION" in cols and "RESPONSE" in cols:
                ins = tbl["INSTRUCTION"].to_pylist()
                res = tbl["RESPONSE"].to_pylist()
                texts = [f"问题：{ins[i]}\n回答：{res[i]}" for i in idxs]
            else:
                tcol = "text" if "text" in cols else ("content" if "content" in cols else cols[0])
                col_d = tbl[tcol].to_pylist()
                texts = [str(col_d[i] or "") for i in idxs]
        elif jsons:
            with open(jsons[0], "r", encoding="utf-8", errors="ignore") as f:
                all_lines = f.readlines()
            tot_rows = len(all_lines)
            for line in rng.sample(all_lines, min(300, len(all_lines))):
                obj = json.loads(line)
                q = obj.get("instruction", "")
                inp = obj.get("input", "")
                a = obj.get("output", "")
                texts.append(f"问题：{q}{(' ' + inp) if inp else ''}\n回答：{a}")
        if not texts:
            continue
        encs = TOK.encode_batch(texts)
        lens = [len(e.ids) for e in encs]
        est_B = tot_rows * np.mean(lens) / 1e9
        ad = sum(1 for t in texts if AD_RE.search(t)) / len(texts) * 100
        seo = sum(1 for t in texts if SEO_RE.search(t)) / len(texts) * 100
        story = sum(1 for t in texts if STORY_RE.search(t)) / len(texts) * 100
        print(f"[{sub.name:40s}] rows={tot_rows:9,d} | est={est_B:5.3f}B | med_tok={int(np.median(lens)):4d} | ad={ad:4.1f}% seo={seo:4.1f}% story={story:4.1f}%", flush=True)
        print(f"  sample: {texts[0][:170].replace(chr(10), ' ')}", flush=True)

if __name__ == "__main__":
    main()
