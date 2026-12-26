#!/usr/bin/env python3
"""
Step 2 of the audio-visual branch: compare lip_text with audio_text and write
per-video mismatch scores in the same format as batch_eval_videos.py output, so
analyze_eval.py and fuse_scores.py can use them directly.

  python av_features.py --transcripts results\\favc_transcripts.csv --name favc_av ^
      --metric ned --out results\\favc_av_scores.csv
  python analyze_eval.py --scores results\\favc_av_scores.csv --label_col av_label ^
      --out_dir results\\av_report

Metrics (audio transcript = reference, lip transcript = hypothesis; higher = more mismatch):
  wer   word error rate (can exceed 1; clipped to 1 in the score)
  cer   character error rate
  ned   normalized edit distance over words: lev / max(len_audio, len_lip)   [default]
  phon  word error rate on metaphone codes (needs `pip install jellyfish`; NaN otherwise)

Videos with too little speech (fewer than --min_words audio words) or a
transcription error get `error` set and are EXCLUDED from analyze_eval; their
counts are printed so you can see how much of each category was dropped. Use
--label_col av_label in analyze_eval: a real face with cloned audio is fake in
the audio-visual truth.

Text is lower-cased and stripped of punctuation. Spoken numbers vs digits (Whisper
often writes "5", a lip reader writes "five") will inflate mismatch slightly; if
that matters install `num2words` and pass --expand_numbers.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def lev(a, b):
    """Levenshtein distance between two sequences."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm(t, expand_numbers=False):
    t = t.lower() if isinstance(t, str) else ""
    if expand_numbers:
        from num2words import num2words
        t = re.sub(r"\d+", lambda m: " " + num2words(int(m.group())) + " ", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def phon_codes(words):
    import jellyfish
    return [jellyfish.metaphone(w) or w for w in words]


def metrics(lip, aud, use_phon):
    wl, wa = lip.split(), aud.split()
    d_w = lev(wa, wl)
    out = {"n_words_audio": len(wa), "n_words_lip": len(wl),
           "wer": d_w / max(1, len(wa)),
           "cer": lev(list(aud), list(lip)) / max(1, len(aud)),
           "ned": d_w / max(len(wa), len(wl), 1)}
    out["phon"] = (lev(phon_codes(wa), phon_codes(wl)) / max(1, len(wa))) if use_phon else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="av")
    ap.add_argument("--metric", default="ned", choices=["wer", "cer", "ned", "phon"])
    ap.add_argument("--min_words", type=int, default=4)
    ap.add_argument("--expand_numbers", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.transcripts)
    for c in ("lip_text", "audio_text", "error"):
        df[c] = df[c].fillna("").astype(str)
    use_phon = False
    try:
        import jellyfish  # noqa: F401
        use_phon = True
    except ImportError:
        if args.metric == "phon":
            raise SystemExit("--metric phon needs: pip install jellyfish")

    rows = []
    for _, r in df.iterrows():
        lip, aud = norm(r.lip_text, args.expand_numbers), norm(r.audio_text, args.expand_numbers)
        m = metrics(lip, aud, use_phon)
        err = r.error
        if not err and m["n_words_audio"] < args.min_words:
            err = "no_speech"
        score = min(1.0, m[args.metric]) if not np.isnan(m[args.metric]) else np.nan
        rows.append({
            "vid_key": r.vid_key, "path": r.path, "dataset": args.name, "method": r.method,
            "split": r.split, "label": r.label, "av_label": r.av_label,
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
            "mean_prob": round(score, 5), "median_prob": round(score, 5),
            "top30_prob": round(score, 5), "max_prob": round(score, 5), "error": err})
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    kept = out[out.error == ""]
    print(f"{len(out)} videos | usable {len(kept)} | excluded {len(out) - len(kept)}")
    print("\nExcluded by reason (per method):")
    ex = out[out.error != ""]
    print(ex.groupby(["method", ex.error.str.slice(0, 30)]).size().to_string() if len(ex) else "  none")
    print(f"\nMean {args.metric} per method (higher = more lip/audio mismatch):")
    print(kept.groupby(["method"]).agg(n=("vid_key", "size"), mean=(args.metric, "mean"),
                                        median=(args.metric, "median")).round(3).to_string())
    print("\nSaved", args.out)


if __name__ == "__main__":
    main()
