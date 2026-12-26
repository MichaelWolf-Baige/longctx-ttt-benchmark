#!/usr/bin/env python3
"""
Fast 8-min patch: Rebuilds ONLY stage2_anneal_4096 (2.0B, 4 shards) in 04_final_bins_17b/
with independent strict s2_econ_cap <= 0.22 for C0 & C1, then re-runs Final-Data Gate-2 Audit
and updates dataset_manifest.json + .done. Does NOT touch stage1_base_2048 (already 100% PASS).
"""
import json, random, sys, time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, "./data/v5_200m_commonsense/scripts")
import v5_p04_build_final_17b as p4

OUT_DIR = p4.OUT_DIR
TMP_DIR = p4.TMP_DIR
REP_PATH = p4.REP_PATH
SEED = 20261220

def pack_s2_bucket(args):
    bname, s2_tgt, is_zh, econ_cap, fim_rate, specs, bench_fps, seed_off = args
    t0 = time.time()
    rng = random.Random(SEED + seed_off)
    tok = Tokenizer.from_file(p4.TOK_PATH)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    rows_need = s2_tgt // 4096
    f_out = open(TMP_DIR / f"stage2_anneal_4096__{bname}.bin", "wb")
    rows_got = 0
    buf = []
    econ_toks = 0
    tot_toks = 0
    topics = Counter()

    def write_ids(ids):
        nonlocal rows_got, buf
        ids = [i for i in ids if i not in p4.STRAY_SPECIAL_IDS and i != p4.EOS_ID]
        if len(ids) < 64: return False
        pack_ids = p4.apply_fim(ids, rng) if (fim_rate > 0 and 100 <= len(ids) <= 4080 and rng.random() < fim_rate) else ids
        buf.extend(pack_ids); buf.append(p4.EOS_ID)
        while len(buf) >= 4096 and rows_got < rows_need:
            np.array(buf[:4096], dtype=np.uint16).tofile(f_out)
            buf = buf[4096:]
            rows_got += 1
        return True

    for sp in specs:
        sp_tgt = sp["s2_target"]
        sp_got = 0
        rules = sp.get("rules", {})
        batch = []

        def flush(b):
            nonlocal sp_got, econ_toks, tot_toks
            if not b: return
            encs = tok.encode_batch([x[0] for x in b])
            for (txt, topic), enc in zip(b, encs):
                if sp_got >= sp_tgt or rows_got >= rows_need: break
                ids = enc.ids
                nt = len(ids)
                if nt < 64 or (rules.get("max_tok") and nt > rules["max_tok"]): continue
                if is_zh and econ_cap < 1.0 and topic == "econ_law_soc" and econ_toks >= s2_tgt * econ_cap:
                    continue
                if write_ids(ids):
                    sp_got += nt; tot_toks += nt; topics[topic] += nt
                    if topic == "econ_law_soc": econ_toks += nt

        for txt, ep in p4.iter_docs_from_spec(sp, rng):
            if sp_got >= sp_tgt or rows_got >= rows_need: break
            clean_txt, reason = p4.sanitize_and_filter(txt, is_zh, rules, bench_fps)
            if reason: continue
            topic = p4.classify_zh_topic(clean_txt) if is_zh else "en_or_code"
            if is_zh and econ_cap < 1.0 and topic == "econ_law_soc" and econ_toks >= s2_tgt * econ_cap:
                continue
            batch.append((clean_txt, topic))
            if len(batch) >= 1024:
                flush(batch); batch = []
        flush(batch)

    f_out.close()
    print(f"  [S2/{bname}] {rows_got*4096/1e6:.1f}M/{s2_tgt/1e6:.1f}M | topics={ {k: round(100*v/max(1,tot_toks),1) for k,v in topics.most_common(4)} } | {time.time()-t0:.0f}s", flush=True)
    return bname

def main():
    t0 = time.time()
    bench_fps = p4.load_bench_fps()
    s2 = p4.STAGE_TARGETS["stage2_anneal_4096"]["buckets"]
    V42, DS, RAW_NQ = p4.V42, p4.DS, p4.RAW_NQ

    jobs = [
        ("C0_zh_commonsense_web", s2["C0_zh_commonsense_web"], True, 0.22, 0.0, [
            {"name": "cci3hq_edu", "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["cci3hq_edu"], "min_score": 3.8, "s2_target": 180_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "ufw_zh",     "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["ufw_zh"],     "min_score": 3.5, "s2_target": 140_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "fwcn45_edu", "kind": "parquet_dir", "path": str(V42/"D0_zh_edu"), "src_vals": ["fwcn45_edu"], "min_score": 3.8, "s2_target":  90_000_000, "max_epochs": 1, "rules": {"no_news": True}},
        ], bench_fps, 11),
        ("C1_zh_wiki_book_prose", s2["C1_zh_wiki_book_prose"], True, 0.22, 0.0, [
            {"name": "deepseek_tb",  "kind": "parquet_dir", "path": str(V42/"D1_zh_wiki_book"), "src_vals": ["deepseek_zh_textbooks_12k"], "s2_target":   9_000_000, "max_epochs": 1, "rules": {}},
            {"name": "wikimedia_zh", "kind": "parquet_dir", "path": str(V42/"D1_zh_wiki_book"), "src_vals": ["wikimedia_zh_20231101"],     "s2_target": 180_000_000, "max_epochs": 1, "rules": {"no_wiki_tail": True}},
            {"name": "fwcn45_long",  "kind": "parquet_dir", "path": str(V42/"D1_zh_wiki_book"), "src_vals": ["fwcn45_long_textbook"],      "min_score": 3.8, "s2_target": 260_000_000, "max_epochs": 1, "rules": {"no_news": True}},
            {"name": "zh_skypile",   "kind": "jsonl_dir",   "path": str(DS/"moe_pretrain_v1/00_raw/zh_skypile"),                           "s2_target": 120_000_000, "max_epochs": 1, "rules": {"no_news": True}},
        ], bench_fps, 12),
        ("C1b_zh_narrative_qa", s2["C1b_zh_narrative_qa"], True, 1.0, 0.0, [
            {"name": "top100_novels", "kind": "novel_txt_dir", "path": str(RAW_NQ/"top100_novels"), "s2_target":  30_000_000, "max_epochs": 2, "rules": {"no_novel_slang": True, "max_tok": 2048}},
            {"name": "nonh_novels",   "kind": "novel_txt_dir", "path": str(RAW_NQ/"nonh_novels"),   "s2_target":  50_000_000, "max_epochs": 2, "rules": {"no_novel_slang": True, "max_tok": 2048}},
            {"name": "zhihu_kol",     "kind": "zhihu_parquet", "path": str(RAW_NQ/"zhihu_kol"),     "s2_target": 165_000_000, "max_epochs": 2, "rules": {"no_novel_slang": True, "max_tok": 2048}},
            {"name": "coig_cqia",     "kind": "jsonl_dir",     "path": str(RAW_NQ/"coig_cqia"),     "s2_target":  30_000_000, "max_epochs": 2, "rules": {"max_tok": 2048}},
            {"name": "firefly_1p1m",  "kind": "jsonl_dir",     "path": str(RAW_NQ/"firefly_1p1m"),  "s2_target":  30_000_000, "max_epochs": 2, "rules": {"max_tok": 2048}},
        ], bench_fps, 13),
        ("C2_en_general_qa", s2["C2_en_general_qa"], False, 1.0, 0.0, [
            {"name": "en_fineweb_edu",        "kind": "parquet_dir",    "path": str(DS/"moe_pretrain_v1/00_raw/en_fineweb_edu"),                       "s2_target": 120_000_000, "max_epochs": 1, "rules": {}},
            {"name": "en_cosmopedia_v2",      "kind": "parquet_dir",    "path": str(DS/"moe_pretrain_v1/00_raw/en_cosmopedia_v2"),                     "s2_target":  40_000_000, "max_epochs": 1, "rules": {"no_synth_tmpl": True}},
            {"name": "dolmino_stackexchange", "kind": "jsonl_dir",      "path": str(DS/"moe_pretrain_v2_industrial/00_raw_new/dolmino_stackexchange"), "s2_target": 100_000_000, "max_epochs": 1, "rules": {}},
            {"name": "stem_webinstruct_qa",   "kind": "webinstruct_qa", "path": str(DS/"moe_pretrain_v2_industrial/00_raw_new/stem_webinstruct"),      "s2_target":  45_000_000, "max_epochs": 1, "rules": {}},
        ], bench_fps, 14),
        ("C3_code_python_core", s2["C3_code_python_core"], False, 1.0, 0.15, [
            {"name": "py_algo_opc", "kind": "parquet_dir", "path": str(V42/"D4_code_algo"), "src_vals": ["ultracode_l3_py", "opc_sft_stage2"], "s2_target": 155_000_000, "max_epochs": 1, "rules": {}},
            {"name": "py_web",      "kind": "parquet_dir", "path": str(V42/"D3_code_web"),  "src_vals": ["ultracode_l2_py"],                   "s2_target":  50_000_000, "max_epochs": 1, "rules": {}},
        ], bench_fps, 15),
        ("C4_math_elem_logic", s2["C4_math_elem_logic"], False, 1.0, 0.0, [
            {"name": "zh_math_pure",  "kind": "parquet_dir", "path": str(V42/"D2_zh_math_logic"), "s2_target":  75_000_000, "max_epochs": 2, "rules": {"no_code_leak": True, "no_news": True, "max_tok": 2048}},
            {"name": "en_math_clean", "kind": "parquet_dir", "path": str(V42/"D5_math_en_elite"), "src_vals": ["finemath_4p", "infiwebmath_4p"], "s2_target": 180_000_000, "max_epochs": 1, "rules": {"max_tok": 2048}},
        ], bench_fps, 16),
    ]

    with ProcessPoolExecutor(max_workers=3) as ex:
        bnames = list(ex.map(pack_s2_bucket, jobs))

    m_s2 = p4.interleave_and_audit_stage("stage2_anneal_4096", p4.STAGE_TARGETS["stage2_anneal_4096"], bnames, bench_fps)
    dman = json.loads((OUT_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    dman["stages"]["stage2_anneal_4096"] = m_s2
    dman["total_tokens_B"] = round(dman["stages"]["stage1_base_2048"]["total_tokens_B"] + m_s2["total_tokens_B"], 4)
    dman["all_gates_passed"] = bool(dman["stages"]["stage1_base_2048"]["final_bin_audit"]["all_gates_passed"] and m_s2["final_bin_audit"]["all_gates_passed"])
    dman["s2_econ_patched_at"] = time.strftime("%F %T")
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(dman, indent=2, ensure_ascii=False), encoding="utf-8")
    REP_PATH.write_text(json.dumps(dman, indent=2, ensure_ascii=False), encoding="utf-8")
    if dman["all_gates_passed"]:
        (OUT_DIR / ".done").write_text("ok")
    print(f"=== [S2 PATCH DONE] total={dman['total_tokens_B']}B | ALL_GATES_PASSED={dman['all_gates_passed']} in {(time.time()-t0)/60:.1f}m ===", flush=True)

if __name__ == "__main__":
    main()
