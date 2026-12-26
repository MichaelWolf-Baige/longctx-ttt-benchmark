#!/usr/bin/env python3
"""
V5-200M 8-Dim Behavioral & Probing Evaluator + 3-Way Comparison (V3.1 vs V4.1 vs V5-Pilot).
Evaluates Position-wise Loss (0-512/512-1024/1024-2048), Token Entropy, Temp=0.7 Distinct-2/4,
0-shot vs 3-shot ICL gain, Greedy & Temp=0.7 Behavioral Probes, and writes unified 3-way JSON.
"""
import sys, json, time, torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from pathlib import Path
from importlib.machinery import SourceFileLoader
from transformers import AutoTokenizer

ROOT = Path(".")
EVAL_DIR = ROOT / "v41_eval"
RES_DIR = EVAL_DIR / "proxy_ab_results"
OUT_JSON = ROOT / "dataset/v5_200m_commonsense/reports/ab_comparison_v31_v41_v5pilot.json"

mod = SourceFileLoader("tmod", str(EVAL_DIR / "train_v41_dense125m.py")).load_module()
MiniMindDense125M = mod.MiniMindDense125M
tok = AutoTokenizer.from_pretrained(str(ROOT / "dataset/v3_pretrain_30b/tokenizer_v3_patched"))
device = torch.device("cuda:0")

PROBES = [
    ("生活物理常识", "冬天刚从冰箱里拿出来的冰镇可乐放在温暖的客厅桌子上，过了一会儿瓶身外面会出现很多小水珠，这是因为"),
    ("日常健康常识", "如果不小心被开水烫伤了手指，第一时间最正确的处理方法是"),
    ("历史地理常识", "中国历史上第一个大一统的封建王朝是秦朝，建立者是嬴政。秦始皇统一六国后，为了巩固统治采取了"),
    ("成语语境补全", "他虽然平时话不多，但关键时刻总能一针见血地指出问题的核心，真是"),
    ("日常叙事对话", "周末下午，小明和妈妈一起去菜市场买菜。走到水果摊前，妈妈问摊主：“这苹果怎么卖？”摊主笑着说："),
    ("科普因果解释", "为什么天空在晴朗的白天看起来是蓝色的，而到了傍晚太阳落山时却常常变成橘红色？从物理学角度来看，"),
    ("基础英文常识", "Water boils at 100 degrees Celsius at standard atmospheric pressure. When you climb a high mountain, the boiling point of water"),
    ("中文基础逻辑", "如果所有的猫都喜欢吃鱼，而小白是一只猫，那么我们可以确定"),
]

ICL_0 = "问题：北京是中国的首都。那么东京是哪个国家的首都？\n答案："
ICL_3 = (
    "问题：巴黎是哪个国家的首都？\n答案：法国\n\n"
    "问题：伦敦是哪个国家的首都？\n答案：英国\n\n"
    "问题：柏林是哪个国家的首都？\n答案：德国\n\n"
    "问题：东京是哪个国家的首都？\n答案："
)
ans_ids = tok.encode("日本", add_special_tokens=False)

def load_long_seqs():
    vh = pq.read_table(str(ROOT / "dataset/v4_pretrain_30b/03_curated_parquet_v41/val_holdout/D1_zh_wiki_book.parquet"), columns=["text"])
    seqs = []
    for t in vh["text"].to_pylist():
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) >= 2049:
            seqs.append(ids[:2049])
            if len(seqs) >= 24:
                break
    return seqs

def rep_4gram_rate(ids):
    if len(ids) < 8:
        return 0.0
    grams = [tuple(ids[i:i+4]) for i in range(len(ids)-3)]
    return round(100.0 * (1.0 - len(set(grams)) / len(grams)), 1)

@torch.no_grad()
def eval_ckpt_8dim(ckpt_path, long_seqs):
    model = MiniMindDense125M(vocab=32064, d=768, layers=12, nh=12, nkv=4, inter=3072, max_len=4096, rope_theta=500000.0).to(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()

    pos_losses = {"0-512": [], "512-1024": [], "1024-2048": []}
    entropies = []
    for seq in long_seqs:
        x = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(x[:, :-1], return_logits=True)[0].float()
        targets = x[0, 1:]
        losses = F.cross_entropy(logits, targets, reduction="none")
        pos_losses["0-512"].append(losses[:512].mean().item())
        pos_losses["512-1024"].append(losses[512:1024].mean().item())
        pos_losses["1024-2048"].append(losses[1024:2048].mean().item())
        probs = F.softmax(logits[:512], dim=-1)
        entropies.append(-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean().item())

    # Greedy probes
    greedy_probes = []
    for tag, pr in PROBES:
        ids = tok.encode(pr, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = []
        for _ in range(85):
            nxt = int(model(x, return_logits=True)[0, -1].argmax().item())
            if nxt == 0: break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        greedy_probes.append({"tag": tag, "rep4": rep_4gram_rate(out), "text": tok.decode(out, skip_special_tokens=False)})

    # Temp=0.7 top_p=0.9 diversity
    torch.manual_seed(42)
    d2_list, d4_list, temp_probes = [], [], []
    for tag, pr in PROBES:
        ids = tok.encode(pr, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = []
        for _ in range(90):
            logits = model(x, return_logits=True)[0, -1].float() / 0.7
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            sp[cdf - sp > 0.9] = 0.0
            sp = sp / sp.sum()
            nxt = int(si[torch.multinomial(sp, 1)].item())
            if nxt == 0: break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        g2 = [tuple(out[i:i+2]) for i in range(max(0, len(out)-1))]
        g4 = [tuple(out[i:i+4]) for i in range(max(0, len(out)-3))]
        d2_list.append(len(set(g2)) / max(1, len(g2)))
        d4_list.append(len(set(g4)) / max(1, len(g4)))
        temp_probes.append({"tag": tag, "text": tok.decode(out, skip_special_tokens=False)})

    def target_logp(pr_str):
        p_ids = tok.encode(pr_str, add_special_tokens=False)
        full = p_ids + ans_ids
        x = torch.tensor([full], dtype=torch.long, device=device)
        logits = model(x[:, :-1], return_logits=True)[0].float()
        return sum(F.log_softmax(logits[len(p_ids) - 1 + idx], dim=-1)[tid].item() for idx, tid in enumerate(ans_ids))

    icl0, icl3 = target_logp(ICL_0), target_logp(ICL_3)
    del model
    torch.cuda.empty_cache()
    return {
        "pos_loss": {k: round(sum(v)/len(v), 4) for k, v in pos_losses.items()},
        "mean_token_entropy": round(sum(entropies)/len(entropies), 3),
        "greedy_mean_rep4": round(sum(p["rep4"] for p in greedy_probes)/len(greedy_probes), 1),
        "sample_distinct_2": round(sum(d2_list)/len(d2_list), 3),
        "sample_distinct_4": round(sum(d4_list)/len(d4_list), 3),
        "icl_0shot_logp": round(icl0, 3),
        "icl_3shot_logp": round(icl3, 3),
        "icl_gain": round(icl3 - icl0, 3),
        "greedy_probes": greedy_probes,
        "temp0.7_probes": temp_probes,
    }

def extract_eval_summary(eval_json_path):
    d = json.loads(Path(eval_json_path).read_text(encoding="utf-8"))
    meta = d["meta_eval_v2"]
    ood = float(meta["bpb"]["mean_5_unbiased"])
    m2 = float(meta["summary"]["core_m2_cf_byte"]) / 100.0
    m4 = float(meta["summary"]["mean_m4_correct_prob"]) / 100.0
    code = float(d["summary"]["mean_code_pass_at_1"])
    return {
        "mean_5_unbiased_ood_bpb": round(ood, 5),
        "ood_breakdown": meta["bpb"],
        "core_m2_cf_byte": round(m2, 5),
        "mean_m4_correct_prob": round(m4, 5),
        "humaneval_pass_at_1": d["summary"]["humaneval_pass_at_1"],
        "mbpp_pass_at_1": d["summary"]["mbpp_pass_at_1"],
        "mbpp_ast_valid": d["summary"]["mbpp_ast_valid"],
        "Unbiased_OOD_Composite": round(0.45 * (-ood) + 0.30 * m2 + 0.25 * code, 6),
    }

def main():
    v5_ckpt = sys.argv[1]
    long_seqs = load_long_seqs()
    v5_pro = eval_ckpt_8dim(v5_ckpt, long_seqs)
    out = {
        "created": time.strftime("%F %T"),
        "V3.1": extract_eval_summary(RES_DIR / "eval_v31_1p5b_v2.json"),
        "V4.1": extract_eval_summary(RES_DIR / "eval_v41_1p5b_v2.json"),
        "V5_Pilot": {**extract_eval_summary(RES_DIR / "eval_v5_pilot_1p5b_v2.json"), "pro_8dim": v5_pro},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== [V5-200M 8-DIM 3-WAY COMPARISON COMPLETE] ===", flush=True)
    for k in ["V3.1", "V4.1", "V5_Pilot"]:
        s = out[k]
        print(f"  {k:10s} | OOD_BPB={s['mean_5_unbiased_ood_bpb']} | M2={s['core_m2_cf_byte']*100:.2f}% | M4={s['mean_m4_correct_prob']*100:.2f}% | MBPP_AST={s['mbpp_ast_valid']*100:.1f}% | Unbiased_Comp={s['Unbiased_OOD_Composite']}")

if __name__ == "__main__":
    main()
