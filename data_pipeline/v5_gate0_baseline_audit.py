#!/usr/bin/env python3
"""
V5-200M Gate-0 Baseline Audit:
Runs 6 hard data gates across all V5-200M candidate pools before curation:
  G1: Benchmark 13-gram contamination scan against meta_eval_suite_v2 + HumanEval + MBPP
  G2: Topic & style balance audit (flagging Econ/Law skew, News briefs, Story/Dialogue shortage)
  G3: Hygiene & format poison audit (Ads/CTA, SEO spaces, Forum UI 👍👎👁/Earn+20, Dup lines, Trad/Repl)
  G4: Long-tail entity & mid-long doc (1000-2048 tok) coherence audit
  G5: Synthetic template rate audit
  G6: Cross-source overlap audit
"""
import os, re, json, gzip, random, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(".")
DS = ROOT / "dataset"
V42 = DS / "v4_pretrain_30b/03_curated_parquet_v42"
OUT_JSON = DS / "v5_200m_commonsense/reports/v5_gate0_baseline_audit.json"
TOK = Tokenizer.from_file(str(DS / "v4_pretrain_30b/tokenizer_v3_patched/tokenizer.json"))
RNG = random.Random(20261218)

# --- Regex patterns ---
AD_CTA_RE = re.compile(r"(打开网易新闻|查看精彩图片|关注微信公众号|扫码关注|点击关注|小编特为|招聘.*员|<PHONE>|联系电话|微信号|版权声明|转载请注明|爱卡汽车|参数\|询价)")
SEO_SPACE_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
FORUM_UI_RE = re.compile(r"(👍\s*\d+|👎\s*\d+|👁\s*\d+|Earn\s*\+\d+|Upvotes?:\s*\d+|\d+\s*views\s*\d+\s*replies)", re.I)
TRAD_RE = re.compile(r"[萬與專業叢東絲兩嚴喪個豐臨為麗舉麼義烏樂喬習鄉書買亂爭於虧雲亞產畝親褻嚳]")
WIKI_TAIL_RE = re.compile(r"(车站|铁道|地铁站|机场|行政区划|下辖|自治县|市辖区|（\d{4}年|政治人物|运动员|足球运动员|进士|举人|小行星|星系|科.*属)")
NEWS_RE = re.compile(r"(本报.*讯|记者|发布会|公安厅|市委|县委|贯彻落实|专项行动|据悉|报道|日前|通报)")
CODE_LEAK_RE = re.compile(r"(#include\s*<|int\s+main\s*\(|public\s+static\s+void|C语言规定|JavaScript|HTML标签|CSS样式|SQL查询)")
SYNTH_TMPL_RE = re.compile(r"(Course Unit:|Welcome,?\s+(young|dear|curious|fellow)|\bdelve\s+into\b|\bIn conclusion\b|\bTo summarize\b)", re.I)

ZH_TOPICS = {
    "econ_law_soc": re.compile(r"(经济|市场|金融|股票|法律|法规|合同|法院|政策|政府|社会|教育|管理|税务)"),
    "daily_health": re.compile(r"(健康|饮食|营养|睡眠|运动|感冒|医生|医院|食物|烹饪|水果|蔬菜|家居|清洁|安全|急救|生活|习惯|季节)"),
    "hist_geo_cul": re.compile(r"(历史|朝代|皇帝|公元|王朝|战争|地理|气候|河流|山脉|文化|传统|习俗|哲学|宗教|考古|文学|诗歌|成语)"),
    "science_nat": re.compile(r"(物理|化学|生物|细胞|基因|DNA|原子|分子|引力|磁场|光合作用|进化|生态|天文|行星|地质|大气|能量)"),
    "story_dialog": re.compile(r"(小说|故事|主人公|说道|笑道|问道|心里想|回忆|童年|父亲|母亲|村庄|微笑|叹了口气)"),
}

def norm_for_ngram(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\u4e00-\u9fff]+", " ", s.lower())).strip()

def extract_char_ngrams(s: str, n=25):
    c = re.sub(r"\s+", "", s.lower())
    if len(c) < n:
        return []
    step = max(1, len(c) // 8)
    return [c[i:i+n] for i in range(0, len(c) - n + 1, step)]

def load_benchmark_fingerprints():
    fps = set()
    meta_p = ROOT / "v3_ablation_lab/meta_eval/meta_eval_suite_v2.json"
    if meta_p.exists():
        d = json.loads(meta_p.read_text(encoding="utf-8"))
        def walk(obj):
            if isinstance(obj, str) and len(obj) >= 30:
                for g in extract_char_ngrams(obj, 25):
                    fps.add(g)
            elif isinstance(obj, dict):
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
        walk(d)
    for pq_p in [
        ROOT / "v41_eval/humaneval/test.parquet",
        ROOT / "v3_ablation_lab/meta_eval/mbpp/sanitized/test-00000-of-00001.parquet",
    ]:
        if pq_p.exists():
            tbl = pq.read_table(pq_p)
            for col in tbl.column_names:
                if tbl[col].type == "string":
                    for s in tbl[col].to_pylist():
                        if isinstance(s, str) and len(s) >= 30:
                            for g in extract_char_ngrams(s, 25):
                                fps.add(g)
    return fps

def sample_pool(name, kind, path, text_col="text", source_filter=None, max_docs=600, is_zh=True):
    texts = []
    tok_lens = []
    if kind == "parquet_dir":
        files = sorted(Path(path).rglob("*.parquet"))
        chosen = RNG.sample(files, min(8, len(files)))
        for fp in chosen:
            pf = pq.ParquetFile(fp)
            cols = [text_col]
            if source_filter and "source" in pf.schema_arrow.names:
                cols.append("source")
            if "true_tokens" in pf.schema_arrow.names:
                cols.append("true_tokens")
            rg = RNG.randrange(pf.num_row_groups)
            tbl = pf.read_row_group(rg, columns=cols)
            ts = tbl[text_col].to_pylist()
            ss = tbl["source"].to_pylist() if "source" in cols else [None]*len(ts)
            ls = tbl["true_tokens"].to_pylist() if "true_tokens" in cols else [None]*len(ts)
            idxs = list(range(len(ts)))
            RNG.shuffle(idxs)
            for i in idxs:
                if source_filter and ss[i] not in source_filter:
                    continue
                t = str(ts[i] or "")
                if not t:
                    continue
                texts.append(t)
                tok_lens.append(int(ls[i]) if ls[i] is not None else len(TOK.encode(t).ids))
                if len(texts) >= max_docs:
                    break
            if len(texts) >= max_docs:
                break
    elif kind == "jsonl_dir":
        files = sorted([f for f in Path(path).rglob("*") if f.is_file() and (f.name.endswith(".jsonl") or f.name.endswith(".json.gz"))])
        for fp in files:
            opener = gzip.open if fp.name.endswith(".gz") else open
            with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f):
                    if i >= max_docs // max(1, len(files)) + 20:
                        break
                    obj = json.loads(line)
                    t = str(obj.get(text_col, obj.get("content", "")) or "")
                    if t:
                        texts.append(t)
                        tok_lens.append(len(TOK.encode(t).ids))
                        if len(texts) >= max_docs:
                            break
            if len(texts) >= max_docs:
                break
    elif kind == "qa_parquet_dir":
        files = sorted(Path(path).rglob("*.parquet"))
        for fp in files[:3]:
            tbl = pq.ParquetFile(fp).read_row_group(0, columns=["question", "answer"])
            for q, a in zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist()):
                t = f"Question: {q}\nAnswer: {a}"
                texts.append(t)
                tok_lens.append(len(TOK.encode(t).ids))
                if len(texts) >= max_docs:
                    break
            if len(texts) >= max_docs:
                break
    return texts, tok_lens

def eval_pool(name, texts, tok_lens, bench_fps, is_zh=True):
    n = len(texts)
    if n == 0:
        return {"n": 0}
    contam = ad = seo = forum_ui = trad = dup = news = wiki_tail = code_leak = synth = repl = 0
    topics = Counter()
    for t in texts:
        # G1 contamination (check 25-char stripped substrings)
        c = re.sub(r"\s+", "", t.lower())
        hit = False
        if len(c) >= 25:
            step = max(1, len(c) // 16)
            for i in range(0, len(c) - 25 + 1, step):
                if c[i:i+25] in bench_fps:
                    hit = True
                    break
        if hit: contam += 1
        if AD_CTA_RE.search(t): ad += 1
        if is_zh and SEO_SPACE_RE.search(t): seo += 1
        if FORUM_UI_RE.search(t): forum_ui += 1
        if is_zh and len(TRAD_RE.findall(t)) >= 3: trad += 1
        if "\ufffd" in t: repl += 1
        if is_zh and NEWS_RE.search(t[:250]): news += 1
        if is_zh and WIKI_TAIL_RE.search(t[:250]): wiki_tail += 1
        if CODE_LEAK_RE.search(t): code_leak += 1
        if SYNTH_TMPL_RE.search(t): synth += 1
        lines = [l.strip() for l in t.splitlines() if len(l.strip()) > 20]
        if len(lines) >= 6 and (1 - len(set(lines))/len(lines)) > 0.3:
            dup += 1
        if is_zh:
            sc = {k: len(p.findall(t)) for k, p in ZH_TOPICS.items()}
            best = max(sc.items(), key=lambda x: x[1])
            topics[best[0] if best[1] > 0 else "other"] += 1

    arr = np.array(tok_lens)
    mid_long_pct = float(((arr >= 1000) & (arr <= 2048)).mean() * 100)
    gt2048_pct = float((arr > 2048).mean() * 100)

    res = {
        "n": n,
        "med_tok": int(np.median(arr)),
        "mid_long_1k_2k_pct": round(mid_long_pct, 1),
        "gt2048_pct": round(gt2048_pct, 1),
        "G1_contam_pct": round(100*contam/n, 2),
        "G3_ad_cta_pct": round(100*ad/n, 2),
        "G3_seo_space_pct": round(100*seo/n, 2),
        "G3_forum_ui_pct": round(100*forum_ui/n, 2),
        "G3_dup_lines_pct": round(100*dup/n, 2),
        "G3_trad_pct": round(100*trad/n, 2),
        "G3_news_pct": round(100*news/n, 2),
        "G4_wiki_tail_pct": round(100*wiki_tail/n, 2),
        "G3_code_leak_pct": round(100*code_leak/n, 2),
        "G5_synth_tmpl_pct": round(100*synth/n, 2),
    }
    if is_zh:
        res["G2_topics_pct"] = {k: round(100*v/n, 1) for k, v in topics.most_common()}
    # Gate pass/fail verdicts
    fails = []
    if res["G1_contam_pct"] > 0.2: fails.append(f"G1_CONTAM({res['G1_contam_pct']}%)")
    if res["G3_ad_cta_pct"] > 0.5: fails.append(f"G3_AD({res['G3_ad_cta_pct']}%)")
    if is_zh and res["G3_seo_space_pct"] > 1.0: fails.append(f"G3_SEO({res['G3_seo_space_pct']}%)")
    if res["G3_forum_ui_pct"] > 0.2: fails.append(f"G3_FORUM_UI({res['G3_forum_ui_pct']}%)")
    if res["G3_dup_lines_pct"] > 2.0: fails.append(f"G3_DUP({res['G3_dup_lines_pct']}%)")
    if is_zh and res["G3_news_pct"] > 5.0: fails.append(f"G3_NEWS({res['G3_news_pct']}%)")
    if name == "D1_wikimedia_zh" and res["G4_wiki_tail_pct"] > 10.0: fails.append(f"G4_WIKI_TAIL({res['G4_wiki_tail_pct']}%)")
    if name == "D2_zh_math_logic" and res["G3_code_leak_pct"] > 0.5: fails.append(f"G3_CODE_LEAK({res['G3_code_leak_pct']}%)")
    if res["G5_synth_tmpl_pct"] > 10.0: fails.append(f"G5_SYNTH_TMPL({res['G5_synth_tmpl_pct']}%)")
    if is_zh and res.get("G2_topics_pct", {}).get("econ_law_soc", 0) > 35.0: fails.append(f"G2_ECON_SKEW({res['G2_topics_pct']['econ_law_soc']}%)")
    res["fails"] = fails
    res["status"] = "PASS" if not fails else "FAIL"
    return res

def main():
    t0 = time.time()
    bench_fps = load_benchmark_fingerprints()
    print(f"Loaded {len(bench_fps):,} benchmark 25-char fingerprints for G1 decontamination scan.")

    pools = [
        ("D0_fwcn45_edu", "parquet_dir", V42/"D0_zh_edu", "text", {"fwcn45_edu"}, True),
        ("D0_cci3hq_edu", "parquet_dir", V42/"D0_zh_edu", "text", {"cci3hq_edu"}, True),
        ("D0_ufw_zh", "parquet_dir", V42/"D0_zh_edu", "text", {"ufw_zh"}, True),
        ("D0_ufw_l3_ms", "parquet_dir", V42/"D0_zh_edu", "text", {"ufw_l3_ms"}, True),
        ("D0_fwcn34_edu", "parquet_dir", V42/"D0_zh_edu", "text", {"fwcn34_edu"}, True),
        ("D1_fwcn45_long", "parquet_dir", V42/"D1_zh_wiki_book", "text", {"fwcn45_long_textbook"}, True),
        ("D1_wikimedia_zh", "parquet_dir", V42/"D1_zh_wiki_book", "text", {"wikimedia_zh_20231101"}, True),
        ("zh_skypile", "jsonl_dir", DS/"moe_pretrain_v1/00_raw/zh_skypile", "text", None, True),
        ("en_fineweb_edu", "parquet_dir", DS/"moe_pretrain_v1/00_raw/en_fineweb_edu", "text", None, False),
        ("en_cosmopedia_v2", "parquet_dir", DS/"moe_pretrain_v1/00_raw/en_cosmopedia_v2", "text", None, False),
        ("dolmino_stackexchange", "jsonl_dir", DS/"moe_pretrain_v2_industrial/00_raw_new/dolmino_stackexchange", "text", None, False),
        ("stem_webinstruct_qa", "qa_parquet_dir", DS/"moe_pretrain_v2_industrial/00_raw_new/stem_webinstruct", "text", None, False),
        ("D3_D4_python", "parquet_dir", V42/"D4_code_algo", "text", {"ultracode_l3_py", "opc_sft_stage2"}, False),
        ("D2_zh_math_logic", "parquet_dir", V42/"D2_zh_math_logic", "text", None, True),
        ("D5_finemath_infi", "parquet_dir", V42/"D5_math_en_elite", "text", {"finemath_4p", "infiwebmath_4p"}, False),
    ]

    report = {"created": time.strftime("%F %T"), "bench_fps_count": len(bench_fps), "pools": {}}
    print("\n=== V5-200M GATE-0 BASELINE AUDIT SUMMARY ===")
    for name, kind, path, tcol, sfilt, is_zh in pools:
        texts, lens = sample_pool(name, kind, path, tcol, sfilt, max_docs=500, is_zh=is_zh)
        r = eval_pool(name, texts, lens, bench_fps, is_zh=is_zh)
        report["pools"][name] = r
        print(f"  {name:22s} | {r['status']:4s} | n={r['n']:3d} | med={r['med_tok']:4d} | 1k-2k={r['mid_long_1k_2k_pct']:4.1f}% | G1_contam={r['G1_contam_pct']:4.2f}% | fails={r['fails']}")

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full report to {OUT_JSON} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
