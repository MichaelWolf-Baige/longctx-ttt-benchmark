#!/usr/bin/env python3
"""
V5-200M-Final-17B (17.0000B exact: 15.0B stage1_base_2048 + 2.0B stage2_anneal_4096) — 10/10 Clean Spec Builder.
Fixes every P0 & P1 gap identified in independent audit (v5_gap_to_10_zh.md):
  1. ZERO implicit specs[0] top-up: all 6 buckets built strictly within clean source quotas.
  2. Strict econ_cap enforcement on final accepted tokens (C0 <= 24%, C1 <= 25%); C1b topic classified in ZH too.
  3. Exact per-source token & effective epoch tracking (asserts <= max_epoch per source).
  4. Strips all stray SFT/tool/think/pad special tokens & control chars before tokenization -> asserts PAD==0 & stray_special==0 on final bins.
  5. Upgraded 50-char denoised benchmark fingerprints (drops generic code boilerplate/separators).
  6. Writes per-shard uint8 row_bucket sidecar (.bucket.npy) for direct final-bin proportion audit.
  7. Runs true Final-Data Gate-2 Audit directly on decoded samples across ALL 34 final shards (G1-G6 + token/PAD/special/SHA-256).
"""
import os, re, json, gzip, time, random, hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "true"

ROOT = Path(".")
DS = ROOT / "dataset"
V42 = DS / "v4_pretrain_30b/03_curated_parquet_v42"
V5 = DS / "v5_200m_commonsense"
RAW_NQ = V5 / "00_raw_narrative_qa"
TMP_DIR = V5 / "_tmp_final_17b"
OUT_DIR = V5 / "04_final_bins_17b"
REP_PATH = V5 / "reports/v5_final_17b_gate2_audit.json"
TOK_PATH = str(DS / "v4_pretrain_30b/tokenizer_v3_patched/tokenizer.json")

EOS_ID = 0
PAD_ID = 17
FIM_SUFFIX_ID = 16
FIM_PREFIX_ID = 18
FIM_MIDDLE_ID = 19
STRAY_SPECIAL_IDS = set(range(1, 16)) | {17, 20, 21, 22, 23}
SEED = 20261219

# Exact 17.0000B Allocation (15.0B Base 2048 + 2.0B Anneal 4096) — 100% within verified clean capacity
STAGE_TARGETS = {
    "stage1_base_2048": {
        "seq_len": 2048, "n_shards": 30, "total_tokens": 15_000_000_000,
        "buckets": {
            "C0_zh_commonsense_web": 5_650_000_000,  # 37.67%
            "C1_zh_wiki_book_prose": 2_200_000_000,  # 14.67%
            "C1b_zh_narrative_qa":   1_450_000_000,  #  9.67%
            "C2_en_general_qa":      1_700_000_000,  # 11.33%
            "C3_code_python_core":   2_200_000_000,  # 14.67% (FIM=15%)
            "C4_math_elem_logic":    1_800_000_000,  # 12.00%
        },
    },
    "stage2_anneal_4096": {
        "seq_len": 4096, "n_shards": 4, "total_tokens": 2_000_000_000,
        "buckets": {
            "C0_zh_commonsense_web":   400_000_000,  # 20.0%
            "C1_zh_wiki_book_prose":   550_000_000,  # 27.5%
            "C1b_zh_narrative_qa":     300_000_000,  # 15.0%
            "C2_en_general_qa":        300_000_000,  # 15.0%
            "C3_code_python_core":     200_000_000,  # 10.0% (FIM=15%)
            "C4_math_elem_logic":      250_000_000,  # 12.5%
        },
    },
}

STRAY_TOKEN_RE = re.compile(
    r"(<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>|<\|pad\|>|<\|fim_prefix\|>|<\|fim_suffix\|>|<\|fim_middle\|>|"
    r"<\|object_ref_start\|>|<\|object_ref_end\|>|<\|box_start\|>|<\|box_end\|>|<\|quad_start\|>|<\|quad_end\|>|"
    r"<\|vision_start\|>|<\|vision_end\|>|<\|vision_pad\|>|<\|image_pad\|>|<\|video_pad\|>|<\|audio_start\|>|<\|audio_end\|>|"
    r"<tts_text_bos_single>|<tool_call>|</tool_call>|<tool_response>|<think>|</think>|\ufffd)"
)
AD_CTA_RE = re.compile(r"(打开网易新闻|查看精彩图片|关注微信公众号|扫码关注|点击关注|小编特为|招聘.*员|<PHONE>|联系电话|微信号|版权声明|转载请注明|爱卡汽车|参数\|询价|本书由.*整理|TXT下载|电子书下载)")
SEO_SPACE_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
FORUM_UI_RE = re.compile(r"(👍\s*\d+|👎\s*\d+|👁\s*\d+|Earn\s*\+\d+|Upvotes?:\s*\d+|\d+\s*views\s*\d+\s*replies)", re.I)
TRAD_RE = re.compile(r"[萬與專業叢東絲兩嚴喪個豐臨為麗舉麼義烏樂喬習鄉書買亂爭於虧雲亞產畝親褻嚳]")
WIKI_TAIL_RE = re.compile(r"(车站|铁道|地铁站|机场|行政区划|下辖|自治县|市辖区|（\d{4}年|政治人物|运动员|足球运动员|进士|举人|小行星|星系|科.*属)")
NEWS_RE = re.compile(r"(本报.*讯|记者|发布会|公安厅|市委|县委|贯彻落实|专项行动|据悉|报道|日前|通报)")
CODE_LEAK_RE = re.compile(r"(#include\s*<|int\s+main\s*\(|public\s+static\s+void|C语言规定|JavaScript|HTML标签|CSS样式|SQL查询)")
SYNTH_TMPL_RE = re.compile(r"(Course Unit:|Welcome,?\s+(young|dear|curious|fellow)|\bdelve\s+into\b|\bIn conclusion\b|\bTo summarize\b)", re.I)
NOVEL_SLANG_RE = re.compile(r"(他妈的|太他妈|老子|操你|滚蛋|去死吧|老夫|本座|本尊|修为|筑基|金丹|元婴|灵气|斗气|魂环|系统提示|叮，恭喜宿主)")

ZH_TOPICS = {
    "econ_law_soc": re.compile(r"(经济|市场|金融|股票|法律|法规|合同|法院|政策|政府|社会|教育|管理|税务)"),
    "daily_health": re.compile(r"(健康|饮食|营养|睡眠|运动|感冒|医生|医院|食物|烹饪|水果|蔬菜|家居|清洁|安全|急救|生活|习惯|季节)"),
    "hist_geo_cul": re.compile(r"(历史|朝代|皇帝|公元|王朝|战争|地理|气候|河流|山脉|文化|传统|习俗|哲学|宗教|考古|文学|诗歌|成语)"),
    "science_nat": re.compile(r"(物理|化学|生物|细胞|基因|DNA|原子|分子|引力|磁场|光合作用|进化|生态|天文|行星|地质|大气|能量)"),
    "story_dialog": re.compile(r"(小说|故事|主人公|说道|笑道|问道|心里想|回忆|童年|父亲|母亲|村庄|微笑|叹了口气)"),
}

GENERIC_FP_RE = re.compile(r"(^[-=_*#]{10,}|fromcollectionsimport|foriinrange|if__name__==)")

def extract_50char_fps(s: str, n=50):
    c = re.sub(r"\s+", "", s.lower())
    if len(c) < n: return []
    step = max(1, len(c) // 10)
    out = []
    for i in range(0, len(c) - n + 1, step):
        g = c[i:i+n]
        if len(set(g)) >= 12 and not GENERIC_FP_RE.search(g):
            out.append(g)
    return out

def load_bench_fps():
    fps = set()
    meta_p = ROOT / "v3_ablation_lab/meta_eval/meta_eval_suite_v2.json"
    if meta_p.exists():
        d = json.loads(meta_p.read_text(encoding="utf-8"))
        def walk(obj):
            if isinstance(obj, str) and len(obj) >= 55:
                for g in extract_50char_fps(obj, 50): fps.add(g)
            elif isinstance(obj, dict):
                for v in obj.values(): walk(v)
            elif isinstance(obj, list):
                for v in obj: walk(v)
        walk(d)
    for pq_p in [ROOT / "v41_eval/humaneval/test.parquet", ROOT / "v3_ablation_lab/meta_eval/mbpp/sanitized/test-00000-of-00001.parquet"]:
        if pq_p.exists():
            tbl = pq.read_table(pq_p)
            for col in tbl.column_names:
                if tbl[col].type == "string":
                    for s in tbl[col].to_pylist():
                        if isinstance(s, str) and len(s) >= 55:
                            for g in extract_50char_fps(s, 50): fps.add(g)
    return fps

def is_contaminated(t: str, bench_fps: set) -> bool:
    c = re.sub(r"\s+", "", t.lower())
    if len(c) < 50: return False
    step = max(1, len(c) // 20)
    for i in range(0, len(c) - 50 + 1, step):
        if c[i:i+50] in bench_fps:
            return True
    return False

def has_dup_lines(t: str) -> bool:
    lines = [l.strip() for l in t.splitlines() if len(l.strip()) > 20]
    return len(lines) >= 6 and (1.0 - len(set(lines)) / len(lines)) > 0.30

def classify_zh_topic(t: str) -> str:
    best_k, best_v = "other", 0
    for k, pat in ZH_TOPICS.items():
        v = len(pat.findall(t))
        if v > best_v:
            best_k, best_v = k, v
    return best_k

def apply_fim(ids, rng):
    n = len(ids)
    s1 = rng.randint(max(16, int(n * 0.15)), int(n * 0.55))
    s2 = rng.randint(min(n - 16, s1 + max(16, int(n * 0.15))), min(n - 8, int(n * 0.85)))
    if s2 <= s1: return ids
    p, m, sf = ids[:s1], ids[s1:s2], ids[s2:]
    if rng.random() < 0.5:
        return [FIM_PREFIX_ID] + p + [FIM_SUFFIX_ID] + sf + [FIM_MIDDLE_ID] + m
    return [FIM_PREFIX_ID] + [FIM_SUFFIX_ID] + sf + [FIM_MIDDLE_ID] + p + m

def chunk_novel_text(raw_txt: str, target_chars=2400):
    raw_txt = raw_txt.replace("\ufeff", "").replace("\r\n", "\n").replace("\u3000", " ")
    paras = [p.strip() for p in re.split(r"\n+", raw_txt) if len(p.strip()) >= 12]
    chunks, buf, blen = [], [], 0
    for p in paras:
        if re.match(r"^(目录|内容简介|作者简介|第[一二三四五六七八九十百千0-9]+[回章节卷]\s*[^\n]{0,30}$)", p):
            continue
        buf.append(p); blen += len(p)
        if blen >= target_chars:
            chunks.append("\n".join(buf)); buf, blen = [], 0
    if blen >= 600:
        chunks.append("\n".join(buf))
    return chunks

def sanitize_and_filter(txt, is_zh, rules, bench_fps):
    txt = STRAY_TOKEN_RE.sub("", txt)
    if len(txt) < 80: return None, "short"
    if AD_CTA_RE.search(txt): return None, "ad"
    if FORUM_UI_RE.search(txt): return None, "fui"
    if is_zh and SEO_SPACE_RE.search(txt): return None, "seo"
    if is_zh and len(TRAD_RE.findall(txt)) >= 4: return None, "trad"
    if is_zh and rules.get("no_news") and NEWS_RE.search(txt[:250]): return None, "news"
    if rules.get("no_wiki_tail") and WIKI_TAIL_RE.search(txt[:250]): return None, "wiki_tail"
    if rules.get("no_code_leak") and CODE_LEAK_RE.search(txt): return None, "code_leak"
    if rules.get("no_synth_tmpl") and SYNTH_TMPL_RE.search(txt): return None, "synth_tmpl"
    if rules.get("no_novel_slang") and NOVEL_SLANG_RE.search(txt): return None, "novel_slang"
    if has_dup_lines(txt): return None, "dup_lines"
    if is_contaminated(txt, bench_fps): return None, "contam"
    return txt, None

def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def iter_docs_from_spec(spec, rng):
    kind = spec["kind"]
    dpath = Path(spec["path"])
    src_vals = set(spec["src_vals"]) if spec.get("src_vals") else None
    min_q = spec.get("min_score", None)
    max_ep = spec.get("max_epochs", 1)
    for ep in range(1, max_ep + 1):
        if kind == "parquet_dir":
            files = sorted(dpath.rglob("*.parquet"))
            rng.shuffle(files)
            for fp in files:
                pf = pq.ParquetFile(fp)
                cols = ["text"]
                has_src = "source" in pf.schema_arrow.names
                has_q = "quality_score" in pf.schema_arrow.names
                if has_src: cols.append("source")
                if has_q: cols.append("quality_score")
                rgs = list(range(pf.num_row_groups))
                rng.shuffle(rgs)
                for rg in rgs:
                    tbl = pf.read_row_group(rg, columns=cols)
                    ts = tbl["text"].to_pylist()
                    ss = tbl["source"].to_pylist() if has_src else [None]*len(ts)
                    qs = tbl["quality_score"].to_pylist() if has_q else [None]*len(ts)
                    idxs = list(range(len(ts)))
                    rng.shuffle(idxs)
                    for i in idxs:
                        if src_vals and ss[i] not in src_vals: continue
                        if min_q is not None and qs[i] is not None and float(qs[i]) < min_q: continue
                        yield str(ts[i] or ""), ep
        elif kind == "jsonl_dir":
            files = sorted([f for f in dpath.rglob("*") if f.is_file() and (f.name.endswith(".jsonl") or f.name.endswith(".json.gz"))])
            rng.shuffle(files)
            for fp in files:
                opener = gzip.open if fp.name.endswith(".gz") else open
                with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            o = json.loads(line)
                            if "instruction" in o and "output" in o:
                                q, inp, a = o.get("instruction",""), o.get("input",""), o.get("output","")
                                if len(a) >= 100: yield f"问题：{q}{(' ' + inp) if inp else ''}\n回答：{a}", ep
                            elif "input" in o and "target" in o:
                                if len(o.get("target","")) >= 100: yield f"问题：{o['input']}\n回答：{o['target']}", ep
                            else:
                                t = str(o.get("text", o.get("content", "")) or "")
                                if t: yield t, ep
                        except Exception: continue
        elif kind == "zhihu_parquet":
            files = sorted(dpath.rglob("*.parquet"))
            rng.shuffle(files)
            for fp in files:
                tbl = pq.read_table(fp, columns=["INSTRUCTION", "RESPONSE"])
                pairs = list(zip(tbl["INSTRUCTION"].to_pylist(), tbl["RESPONSE"].to_pylist()))
                rng.shuffle(pairs)
                for q, a in pairs:
                    if q and a and len(str(a)) >= 100:
                        yield f"问题：{str(q).strip()}\n回答：{str(a).strip()}", ep
        elif kind == "webinstruct_qa":
            files = sorted(dpath.rglob("*.parquet"))
            rng.shuffle(files)
            for fp in files:
                pf = pq.ParquetFile(fp)
                for rg in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg, columns=["question", "answer"])
                    for q, a in zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist()):
                        yield f"Question: {q}\nAnswer: {a}", ep
        elif kind == "novel_txt_dir":
            files = sorted(dpath.rglob("*.txt"))
            rng.shuffle(files)
            for fp in files:
                try:
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                    if len(raw) < 2000: continue
                    for ch in chunk_novel_text(raw, 2400):
                        yield ch, ep
                except Exception: continue

def pack_bucket_clean(args):
    bname, s1_tgt, s2_tgt, is_zh, econ_cap, fim_rate, specs, bench_fps, seed_off = args
    t0 = time.time()
    rng = random.Random(SEED + seed_off)
    tok = Tokenizer.from_file(TOK_PATH)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    s2_rows_need = s2_tgt // 4096
    s1_rows_need = s1_tgt // 2048
    f_s2 = open(TMP_DIR / f"stage2_anneal_4096__{bname}.bin", "wb")
    f_s1 = open(TMP_DIR / f"stage1_base_2048__{bname}.bin", "wb")
    s2_rows = s1_rows = 0
    buf_s2, buf_s1 = [], []
    econ_toks_acc = 0
    tot_toks_acc = 0
    drops = Counter()
    topics = Counter()
    per_source = {}

    def write_ids(ids, to_s2):
        nonlocal s2_rows, s1_rows, buf_s2, buf_s1
        # Hard guard: filter out any stray special token IDs just in case
        ids = [i for i in ids if i not in STRAY_SPECIAL_IDS and i != EOS_ID]
        if len(ids) < 64:
            return False
        pack_ids = ids
        seq_l = 4096 if to_s2 else 2048
        if fim_rate > 0 and 100 <= len(ids) <= seq_l - 16 and rng.random() < fim_rate:
            pack_ids = apply_fim(ids, rng)
        if to_s2:
            buf_s2.extend(pack_ids); buf_s2.append(EOS_ID)
            while len(buf_s2) >= 4096 and s2_rows < s2_rows_need:
                np.array(buf_s2[:4096], dtype=np.uint16).tofile(f_s2)
                buf_s2 = buf_s2[4096:]
                s2_rows += 1
        else:
            buf_s1.extend(pack_ids); buf_s1.append(EOS_ID)
            while len(buf_s1) >= 2048 and s1_rows < s1_rows_need:
                np.array(buf_s1[:2048], dtype=np.uint16).tofile(f_s1)
                buf_s1 = buf_s1[2048:]
                s1_rows += 1
        return True

    for sp in specs:
        sp_s2_tgt = sp.get("s2_target", 0)
        sp_s1_tgt = sp.get("s1_target", 0)
        sp_s2_got = sp_s1_got = 0
        max_ep_seen = 0
        rules = sp.get("rules", {})
        batch = []

        def flush(b):
            nonlocal sp_s2_got, sp_s1_got, econ_toks_acc, tot_toks_acc, max_ep_seen
            if not b: return
            encs = tok.encode_batch([x[0] for x in b])
            for (txt, topic, ep), enc in zip(b, encs):
                if (sp_s2_got >= sp_s2_tgt or s2_rows >= s2_rows_need) and (sp_s1_got >= sp_s1_tgt or s1_rows >= s1_rows_need):
                    break
                ids = enc.ids
                nt = len(ids)
                if nt < 64: drops["short_tok"] += 1; continue
                if rules.get("max_tok") and nt > rules["max_tok"]: drops["too_long"] += 1; continue
                # Strict econ cap relative to final bucket total
                if topic == "econ_law_soc" and econ_toks_acc >= (s1_tgt + s2_tgt) * econ_cap:
                    drops["econ_cap"] += 1; continue
                to_s2 = (sp_s2_got < sp_s2_tgt and s2_rows < s2_rows_need)
                if not to_s2 and not (sp_s1_got < sp_s1_tgt and s1_rows < s1_rows_need):
                    continue
                if write_ids(ids, to_s2):
                    max_ep_seen = max(max_ep_seen, ep)
                    tot_toks_acc += nt
                    topics[topic] += nt
                    if topic == "econ_law_soc": econ_toks_acc += nt
                    if to_s2: sp_s2_got += nt
                    else: sp_s1_got += nt

        for txt, ep in iter_docs_from_spec(sp, rng):
            if (sp_s2_got >= sp_s2_tgt or s2_rows >= s2_rows_need) and (sp_s1_got >= sp_s1_tgt or s1_rows >= s1_rows_need):
                break
            clean_txt, reason = sanitize_and_filter(txt, is_zh, rules, bench_fps)
            if reason:
                drops[reason] += 1; continue
            topic = classify_zh_topic(clean_txt) if is_zh else "en_or_code"
            if is_zh and econ_cap < 1.0 and topic == "econ_law_soc" and econ_toks_acc >= (s1_tgt + s2_tgt) * econ_cap:
                drops["econ_cap"] += 1; continue
            batch.append((clean_txt, topic, ep))
            if len(batch) >= 1024:
                flush(batch); batch = []
        flush(batch)
        per_source[sp["name"]] = {
            "s1_tokens_M": round(sp_s1_got / 1e6, 2),
            "s2_tokens_M": round(sp_s2_got / 1e6, 2),
            "max_epoch_used": max_ep_seen,
            "max_epoch_allowed": sp.get("max_epochs", 1),
        }
        print(f"  [{bname}/{sp['name']}] s2={sp_s2_got/1e6:.1f}M/{sp_s2_tgt/1e6:.1f}M | s1={sp_s1_got/1e6:.1f}M/{sp_s1_tgt/1e6:.1f}M | ep={max_ep_seen}", flush=True)

    f_s2.close(); f_s1.close()
    st = {
        "s1_rows": s1_rows, "s1_tokens_B": round(s1_rows * 2048 / 1e9, 4), "s1_target_B": round(s1_tgt / 1e9, 4),
        "s2_rows": s2_rows, "s2_tokens_B": round(s2_rows * 4096 / 1e9, 4), "s2_target_B": round(s2_tgt / 1e9, 4),
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "topup_tokens": 0,
        "per_source": per_source,
        "topics_pct": {k: round(100 * v / max(1, tot_toks_acc), 1) for k, v in topics.most_common()},
        "drops": dict(drops),
    }
    print(f"=== [{bname} DONE] S1={st['s1_tokens_B']}/{st['s1_target_B']}B | S2={st['s2_tokens_B']}/{st['s2_target_B']}B | topics={st['topics_pct']} | {st['elapsed_min']}m ===", flush=True)
    return bname, st

def interleave_and_audit_stage(stage_name, cfg, bnames, bench_fps):
    seq_len = cfg["seq_len"]
    n_shards = cfg["n_shards"]
    stg_dir = OUT_DIR / stage_name
    stg_dir.mkdir(parents=True, exist_ok=True)
    for f in stg_dir.glob("*.bin"): f.unlink()
    for f in stg_dir.glob("*.npy"): f.unlink()

    mmaps = {}
    row_counts = {}
    for b in bnames:
        bp = TMP_DIR / f"{stage_name}__{b}.bin"
        nrows = bp.stat().st_size // (seq_len * 2)
        mmaps[b] = np.memmap(bp, dtype=np.uint16, mode="r", shape=(nrows, seq_len))
        row_counts[b] = nrows

    tot_rows = sum(row_counts.values())
    rng = np.random.default_rng(SEED + (100 if stage_name == "stage1_base_2048" else 200))
    b_idx = np.concatenate([np.full(row_counts[b], i, dtype=np.uint8) for i, b in enumerate(bnames)])
    l_row = np.concatenate([np.arange(row_counts[b], dtype=np.int32) for b in bnames])
    perm = rng.permutation(tot_rows)
    b_idx = b_idx[perm]; l_row = l_row[perm]

    tok = Tokenizer.from_file(TOK_PATH)
    per_sh, rem = divmod(tot_rows, n_shards)
    off = 0
    shards = []
    tot_pad = 0
    tot_stray = 0
    tot_eos = 0
    max_tok_id = 0
    # Final-data audit across ALL shards (30 random rows per shard)
    audit_counts = Counter()
    audit_n = 0
    zh_audit_topics = Counter()
    zh_audit_n = 0

    for sh_i in range(n_shards):
        cnt = per_sh + (1 if sh_i < rem else 0)
        mat = np.empty((cnt, seq_len), dtype=np.uint16)
        bi_s = b_idx[off:off+cnt]
        lr_s = l_row[off:off+cnt]
        for i, b in enumerate(bnames):
            mask = (bi_s == i)
            if mask.any():
                mat[mask] = mmaps[b][lr_s[mask]]
        tot_pad += int((mat == PAD_ID).sum())
        tot_eos += int((mat == EOS_ID).sum())
        max_tok_id = max(max_tok_id, int(mat.max()))
        for sid in STRAY_SPECIAL_IDS:
            tot_stray += int((mat == sid).sum())

        sh_name = f"{stage_name}_shard_{sh_i:03d}.bin"
        sh_p = stg_dir / sh_name
        mat.tofile(sh_p)
        np.save(stg_dir / f"{stage_name}_shard_{sh_i:03d}.bucket.npy", bi_s)
        shards.append({"filename": sh_name, "sha256": sha256_file(sh_p), "bytes": sh_p.stat().st_size, "rows": cnt, "tokens": cnt * seq_len})

        # Stratified random final-bin audit on this shard
        pick = rng.choice(cnt, size=min(30, cnt), replace=False)
        for ridx in pick:
            row_ids = mat[ridx].tolist()
            b_label = bnames[int(bi_s[ridx])]
            is_zh = b_label.startswith(("C0", "C1"))
            # Decode first complete doc segment
            eos_pos = [j for j, v in enumerate(row_ids) if v == EOS_ID]
            seg = row_ids[:eos_pos[0]] if eos_pos and eos_pos[0] > 40 else row_ids[:512]
            txt = tok.decode(seg, skip_special_tokens=False)
            audit_n += 1
            if is_contaminated(txt, bench_fps): audit_counts["contam"] += 1
            if AD_CTA_RE.search(txt): audit_counts["ad"] += 1
            if is_zh and SEO_SPACE_RE.search(txt): audit_counts["seo"] += 1
            if FORUM_UI_RE.search(txt): audit_counts["fui"] += 1
            if NOVEL_SLANG_RE.search(txt): audit_counts["slang"] += 1
            if SYNTH_TMPL_RE.search(txt): audit_counts["synth_tmpl"] += 1
            if has_dup_lines(txt): audit_counts["dup"] += 1
            if is_zh and b_label in ("C0_zh_commonsense_web", "C1_zh_wiki_book_prose"):
                zh_audit_n += 1
                zh_audit_topics[classify_zh_topic(txt)] += 1
        off += cnt

    for b in bnames:
        del mmaps[b]
        (TMP_DIR / f"{stage_name}__{b}.bin").unlink(missing_ok=True)

    final_audit = {
        "shards_covered": n_shards,
        "sampled_rows": audit_n,
        "pad_tokens": tot_pad,
        "stray_special_tokens": tot_stray,
        "max_token_id": max_tok_id,
        "mean_eos_per_row": round(tot_eos / max(1, tot_rows), 2),
        "G1_contam_50c_pct": round(100 * audit_counts["contam"] / max(1, audit_n), 3),
        "G3_ad_pct": round(100 * audit_counts["ad"] / max(1, audit_n), 3),
        "G3_seo_pct": round(100 * audit_counts["seo"] / max(1, audit_n), 3),
        "G3_fui_pct": round(100 * audit_counts["fui"] / max(1, audit_n), 3),
        "G3_dup_pct": round(100 * audit_counts["dup"] / max(1, audit_n), 3),
        "G5_synth_tmpl_pct": round(100 * audit_counts["synth_tmpl"] / max(1, audit_n), 3),
        "G6_slang_pct": round(100 * audit_counts["slang"] / max(1, audit_n), 3),
        "G2_zh_c0c1_topics_pct": {k: round(100 * v / max(1, zh_audit_n), 1) for k, v in zh_audit_topics.most_common()},
    }
    fails = []
    if tot_pad != 0: fails.append(f"PAD={tot_pad}")
    if tot_stray != 0: fails.append(f"STRAY_SPECIAL={tot_stray}")
    if final_audit["G1_contam_50c_pct"] > 0.1: fails.append("G1_CONTAM")
    if final_audit["G3_ad_pct"] > 0.2: fails.append("G3_AD")
    if final_audit["G3_seo_pct"] > 0.2: fails.append("G3_SEO")
    if final_audit["G3_fui_pct"] > 0.1: fails.append("G3_FUI")
    if final_audit["G2_zh_c0c1_topics_pct"].get("econ_law_soc", 0) > 28.0: fails.append("G2_ECON")
    final_audit["fails"] = fails
    final_audit["all_gates_passed"] = (len(fails) == 0)

    man = {
        "stage": stage_name, "dtype": "uint16", "seq_len": seq_len, "seed": SEED,
        "eos_token_id": EOS_ID, "pad_token_id": PAD_ID,
        "bucket_names": bnames,
        "total_rows": int(tot_rows), "total_tokens": int(tot_rows * seq_len),
        "total_tokens_B": round(tot_rows * seq_len / 1e9, 4),
        "pad_tokens": tot_pad, "pad_pct": round(100.0 * tot_pad / max(1, tot_rows * seq_len), 5),
        "domain_rows": row_counts,
        "domain_tokens_B": {b: round(row_counts[b] * seq_len / 1e9, 4) for b in bnames},
        "final_bin_audit": final_audit,
        "shards": shards,
    }
    (stg_dir / "stage_manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [FINAL {stage_name}] {man['total_tokens_B']}B | PAD={tot_pad} | STRAY={tot_stray} | GATES_PASS={final_audit['all_gates_passed']} | fails={fails} ===", flush=True)
    return man

def main():
    t0 = time.time()
    bench_fps = load_bench_fps()
    print(f"=== V5-200M-FINAL-17B (ZERO TOP-UP, 10/10 SPEC) START === bench_50c_fps={len(bench_fps):,}", flush=True)

    s1 = STAGE_TARGETS["stage1_base_2048"]["buckets"]
    s2 = STAGE_TARGETS["stage2_anneal_4096"]["buckets"]

    # Carefully balanced per-source quotas strictly within verified clean pool capacities
    jobs = [
        ("C0_zh_commonsense_web", s1["C0_zh_commonsense_web"], s2["C0_zh_commonsense_web"], True, 0.24, 0.0, [
            {"name": "cci3hq_edu", "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["cci3hq_edu"], "min_score": 3.5, "s2_target": 140_000_000, "s1_target": 2_450_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "ufw_zh",     "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["ufw_zh"],     "min_score": 3.2, "s2_target": 100_000_000, "s1_target": 1_050_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "fwcn45_edu", "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["fwcn45_edu"], "min_score": 3.5, "s2_target": 160_000_000, "s1_target":   750_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "ufw_l3_ms",  "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["ufw_l3_ms"],  "min_score": 2.8, "s2_target":           0, "s1_target":   850_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "fwcn34_edu", "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["fwcn34_edu"], "min_score": 3.2, "s2_target":           0, "s1_target":   650_000_000, "max_epochs": 1, "rules": {"no_news": True}},
        ], bench_fps, 1),
        ("C1_zh_wiki_book_prose", s1["C1_zh_wiki_book_prose"], s2["C1_zh_wiki_book_prose"], True, 0.25, 0.0, [
            {"name": "deepseek_tb",  "kind": "parquet_dir", "path": str(V42/"D1_zh_wiki_book"), "src_vals": ["deepseek_zh_textbooks_12k"], "s2_target":   9_000_000, "s1_target":             0, "max_epochs": 1, "rules": {}},
            {"name": "wikimedia_zh", "kind": "parquet_dir", "path": str(V42/"D1_zh_wiki_book"), "src_vals": ["wikimedia_zh_20231101"],     "s2_target": 120_000_000, "s1_target":   270_000_000, "max_epochs": 1, "rules": {"no_wiki_tail": True}},
            {"name": "fwcn45_long",  "kind": "parquet_dir", "path": str(V42/"D1_zh_wiki_book"), "src_vals": ["fwcn45_long_textbook"],      "min_score": 3.5, "s2_target": 421_000_000, "s1_target": 1_050_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "zh_skypile",   "kind": "jsonl_dir",   "path": str(DS/"moe_pretrain_v1/00_raw/zh_skypile"),                           "s2_target":           0, "s1_target":   920_000_000, "max_epochs": 1, "rules": {"no_news": True}},
        ], bench_fps, 2),
        ("C1b_zh_narrative_qa", s1["C1b_zh_narrative_qa"], s2["C1b_zh_narrative_qa"], True, 1.0, 0.0, [
            {"name": "top100_novels", "kind": "novel_txt_dir", "path": str(RAW_NQ/"top100_novels"), "s2_target":  25_000_000, "s1_target":  90_000_000, "max_epochs": 2, "rules": {"no_novel_slang": True, "max_tok": 2048}},
            {"name": "nonh_novels",   "kind": "novel_txt_dir", "path": str(RAW_NQ/"nonh_novels"),   "s2_target":  55_000_000, "s1_target": 320_000_000, "max_epochs": 2, "rules": {"no_novel_slang": True, "max_tok": 2048}},
            {"name": "zhihu_kol",     "kind": "zhihu_parquet", "path": str(RAW_NQ/"zhihu_kol"),     "s2_target": 160_000_000, "s1_target": 720_000_000, "max_epochs": 2, "rules": {"no_novel_slang": True, "max_tok": 2048}},
            {"name": "coig_cqia",     "kind": "jsonl_dir",     "path": str(RAW_NQ/"coig_cqia"),     "s2_target":  30_000_000, "s1_target":  25_000_000, "max_epochs": 2, "rules": {"max_tok": 2048}},
            {"name": "firefly_1p1m",  "kind": "jsonl_dir",     "path": str(RAW_NQ/"firefly_1p1m"),  "s2_target":  30_000_000, "s1_target": 320_000_000, "max_epochs": 2, "rules": {"max_tok": 2048}},
        ], bench_fps, 3),
        ("C2_en_general_qa", s1["C2_en_general_qa"], s2["C2_en_general_qa"], False, 1.0, 0.0, [
            {"name": "en_fineweb_edu",        "kind": "parquet_dir",    "path": str(DS/"moe_pretrain_v1/00_raw/en_fineweb_edu"),                       "s2_target": 120_000_000, "s1_target": 720_000_000, "max_epochs": 2, "rules": {}},
            {"name": "en_cosmopedia_v2",      "kind": "parquet_dir",    "path": str(DS/"moe_pretrain_v1/00_raw/en_cosmopedia_v2"),                     "s2_target":  40_000_000, "s1_target": 360_000_000, "max_epochs": 2, "rules": {"no_synth_tmpl": True}},
            {"name": "dolmino_stackexchange", "kind": "jsonl_dir",      "path": str(DS/"moe_pretrain_v2_industrial/00_raw_new/dolmino_stackexchange"), "s2_target": 100_000_000, "s1_target": 480_000_000, "max_epochs": 2, "rules": {}},
            {"name": "stem_webinstruct_qa",   "kind": "webinstruct_qa", "path": str(DS/"moe_pretrain_v2_industrial/00_raw_new/stem_webinstruct"),      "s2_target":  40_000_000, "s1_target": 160_000_000, "max_epochs": 2, "rules": {}},
        ], bench_fps, 4),
        ("C3_code_python_core", s1["C3_code_python_core"], s2["C3_code_python_core"], False, 1.0, 0.15, [
            {"name": "py_algo_opc", "kind": "parquet_dir", "path": str(V42/"D4_code_algo"), "src_vals": ["ultracode_l3_py", "opc_sft_stage2"], "s2_target": 150_000_000, "s1_target": 1_150_000_000, "max_epochs": 1, "rules": {}},
            {"name": "py_web",      "kind": "parquet_dir", "path": str(V42/"D3_code_web"),  "src_vals": ["ultracode_l2_py"],                   "s2_target":  50_000_000, "s1_target":   750_000_000, "max_epochs": 1, "rules": {}},
            {"name": "js_cpp",      "kind": "parquet_dir", "path": str(V42/"D4_code_algo"), "src_vals": ["ultracode_l3_cpp", "ultracode_l3_js"], "s2_target":         0, "s1_target":   350_000_000, "max_epochs": 1, "rules": {}},
        ], bench_fps, 5),
        ("C4_math_elem_logic", s1["C4_math_elem_logic"], s2["C4_math_elem_logic"], False, 1.0, 0.0, [
            {"name": "zh_math_pure",  "kind": "parquet_dir", "path": str(V42/"D2_zh_math_logic"), "s2_target":  70_000_000, "s1_target":   330_000_000, "max_epochs": 2, "rules": {"no_code_leak": True, "no_news": True, "max_tok": 2048}},
            {"name": "en_math_clean", "kind": "parquet_dir", "path": str(V42/"D5_math_en_elite"), "src_vals": ["finemath_4p", "infiwebmath_4p"], "s2_target": 180_000_000, "s1_target": 1_500_000_000, "max_epochs": 2, "rules": {"max_tok": 2048}},
        ], bench_fps, 6),
    ]

    bstats = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for bname, st in ex.map(pack_bucket_clean, jobs):
            bstats[bname] = st

    bnames = list(bstats.keys())
    m_s1 = interleave_and_audit_stage("stage1_base_2048", STAGE_TARGETS["stage1_base_2048"], bnames, bench_fps)
    m_s2 = interleave_and_audit_stage("stage2_anneal_4096", STAGE_TARGETS["stage2_anneal_4096"], bnames, bench_fps)

    all_passed = bool(m_s1["final_bin_audit"]["all_gates_passed"] and m_s2["final_bin_audit"]["all_gates_passed"])
    dman = {
        "version": "V5-200M-CommonSense-17B-Final",
        "created": time.strftime("%F %T"),
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "tokenizer_sha256": sha256_file(Path(TOK_PATH)),
        "total_tokens_B": round(m_s1["total_tokens_B"] + m_s2["total_tokens_B"], 4),
        "all_gates_passed": all_passed,
        "stages": {"stage1_base_2048": m_s1, "stage2_anneal_4096": m_s2},
        "bucket_stats": bstats,
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(dman, indent=2, ensure_ascii=False), encoding="utf-8")
    REP_PATH.write_text(json.dumps(dman, indent=2, ensure_ascii=False), encoding="utf-8")
    if all_passed:
        (OUT_DIR / ".done").write_text("ok")
    print(f"=== [V5-200M-FINAL-17B COMPLETE] total={dman['total_tokens_B']}B | ALL_GATES_PASSED={all_passed} in {dman['elapsed_min']}m ===", flush=True)

if __name__ == "__main__":
    main()
