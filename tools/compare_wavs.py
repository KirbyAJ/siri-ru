#!/usr/bin/env python3
"""Compares two renderings of the same text, e.g. Apple's `say` and siri-ru.

    python3 tools/compare_wavs.py original.wav outputs/lukomorye.wav [--json]

Python 3 and nothing else: both files are read as 16-bit PCM WAV with the standard
library.  The report has

  * the length of each file and their difference,
  * the speech segments of each (runs of sound separated by silence),
  * for every segment of A, where it lies in B - the two loudness envelopes are aligned
    with dynamic time warping - and how much longer or shorter it is there,
  * how alike the loudness envelopes are before and after that alignment (a correlation
    of 1 would mean the same rise and fall of loudness at every moment).

Segments that line up badly or stretch a lot are where the two renderings differ:
another stress, another pause, another pronunciation of a word.  The script does not say
which of the two is right; it says where to listen.
"""

import argparse
import array
import json
import math
import sys
import wave

# quieter than this many dB below the loudest frame counts as silence
DEFAULT_THRESHOLD_DB = 45
# a silent stretch shorter than this does not separate two segments (a stop consonant)
DEFAULT_MIN_GAP_S = 0.12
DEFAULT_MIN_SEGMENT_S = 0.03
# loudness is measured over frames of this length
DEFAULT_FRAME_MS = 20
# the alignment may drift from the straight A-to-B mapping by at most this fraction of the length
DEFAULT_BAND = 0.25
# the alignment works on loudness frames of this length (several of the frames above)
ALIGN_MS = 40


def read_wav(path):
    """(sample rate, samples scaled to -1..1) of a 16-bit PCM WAV file; channels are averaged."""
    with wave.open(path, "rb") as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        if width != 2:
            sys.exit(f"{path}: {width * 8}-bit audio; the script reads 16-bit PCM only")
        raw = w.readframes(w.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if channels > 1:
        def averaged(frame):
            return round(sum(samples[frame * channels:frame * channels + channels]) / channels)
        samples = array.array("h", (averaged(frame) for frame in range(len(samples) // channels)))
    return rate, [s / 32768.0 for s in samples]


def envelope(samples, rate, frame_ms):
    """Loudness of every frame in dB (RMS); -100 for digital silence."""
    size = max(1, rate * frame_ms // 1000)
    out = []
    for start in range(0, len(samples) - size + 1, size):
        acc = 0.0
        for s in samples[start:start + size]:
            acc += s * s
        out.append(10.0 * math.log10(acc / size) if acc > 0.0 else -100.0)
    return out


def segments(env, frame_s, threshold_db, min_gap_s, min_segment_s):
    """Speech segments as (start, end) frame indexes, end exclusive."""
    floor = max(env) - threshold_db
    min_gap = max(1, round(min_gap_s / frame_s))
    min_len = max(1, round(min_segment_s / frame_s))
    runs = []
    start = None
    for i, e in enumerate(env):
        if e > floor:
            if start is None:
                start = i
        elif start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(env)])
    # a short gap is a stop consonant, not a pause: join across it
    merged = []
    for run in runs:
        if merged and run[0] - merged[-1][1] < min_gap:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    return [(a, b) for a, b in merged if b - a >= min_len]


def dtw(a, b, band):
    """Monotone alignment of two sequences with the smallest total squared difference:
    a list of (i, j) indexes from the first frames to the last.  The alignment may drift
    from the straight mapping i -> i * len(b) / len(a) by at most `band` of the length."""
    n, m = len(a), len(b)
    width = int(band * m) + 1
    inf = float("inf")
    # cost of the best alignment to (i, j); row 0 lets the first frame of A meet a run of B
    prev = [0.0]
    for j in range(1, m + 1):
        d = a[0] - b[j - 1]
        prev.append(prev[-1] + d * d)
    # how each cell was reached: 0 diagonal, 1 from the row above, 2 from the left
    ways = []
    for i in range(1, n + 1):
        cur = [inf] * (m + 1)
        row = bytearray(m + 1)
        ai = a[i - 1]
        center = i * m / n
        d = ai - b[0]  # column 0: a run of A may meet the first frame of B, as on row 0
        cur[0] = prev[0] + d * d
        for j in range(max(1, int(center - width)), min(m, int(center + width)) + 1):
            best, way = prev[j], 1
            v = prev[j - 1]
            if v < best:
                best, way = v, 0
            v = cur[j - 1]
            if v < best:
                best, way = v, 2
            d = ai - b[j - 1]
            cur[j] = best + d * d
            row[j] = way
        ways.append(row)
        prev = cur
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((max(i - 1, 0), max(j - 1, 0)))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            way = ways[i - 1][j]
            if way == 1:
                i -= 1
            elif way == 2:
                j -= 1
            else:
                i -= 1
                j -= 1
    path.reverse()
    return path


def pooled(env, factor):
    """The loudness of `factor` consecutive frames as one (their maximum)."""
    if factor <= 1:
        return env
    return [max(env[i:i + factor]) for i in range(0, len(env), factor)]


def correlation(pairs):
    """Pearson correlation of the pairs; 0.0 when a side does not vary."""
    count = len(pairs)
    if count < 2:
        return 0.0
    sx = sum(p[0] for p in pairs)
    sy = sum(p[1] for p in pairs)
    sxx = sum(p[0] * p[0] for p in pairs)
    syy = sum(p[1] * p[1] for p in pairs)
    sxy = sum(p[0] * p[1] for p in pairs)
    den = math.sqrt(max(0.0, count * sxx - sx * sx) * max(0.0, count * syy - sy * sy))
    return (count * sxy - sx * sy) / den if den > 0.0 else 0.0


def compare(path_a, path_b, args):
    rate_a, samples_a = read_wav(path_a)
    rate_b, samples_b = read_wav(path_b)
    frame_s = args.frame_ms / 1000.0
    env_a = envelope(samples_a, rate_a, args.frame_ms)
    env_b = envelope(samples_b, rate_b, args.frame_ms)
    seg_a = segments(env_a, frame_s, args.threshold_db, args.min_gap_s, args.min_segment_s)
    seg_b = segments(env_b, frame_s, args.threshold_db, args.min_gap_s, args.min_segment_s)

    # the alignment is made on coarser frames and then carried to the loudness frames
    factor = max(1, round(ALIGN_MS / args.frame_ms))
    coarse = dtw(pooled(env_a, factor), pooled(env_b, factor), args.band)
    path = []
    where = {}  # frame of A -> (first, last) frame of B aligned with it
    for i, j in coarse:
        for fi in range(i * factor, min((i + 1) * factor, len(env_a))):
            last = min((j + 1) * factor, len(env_b)) - 1
            where[fi] = (j * factor, last)
            for fj in range(j * factor, last + 1):
                path.append((fi, fj))
    aligned = [(env_a[fi], env_b[fj]) for fi, fj in path]

    def in_b(i):
        """(first, last) frame of B aligned with frame i of A; the nearest aligned frame at an edge."""
        while i not in where:
            i += 1 if i < len(env_a) / 2 else -1
        return where[i]

    rows = []
    for number, (s, e) in enumerate(seg_a, 1):
        b_start, b_end = in_b(s)[0], in_b(e - 1)[1] + 1
        dur_a, dur_b = (e - s) * frame_s, (b_end - b_start) * frame_s
        pairs = [(env_a[fi], env_b[fj]) for fi, fj in path if s <= fi < e]
        rows.append({
            "n": number,
            "a_start": round(s * frame_s, 3), "a_end": round(e * frame_s, 3), "a_dur": round(dur_a, 3),
            "b_start": round(b_start * frame_s, 3), "b_end": round(b_end * frame_s, 3), "b_dur": round(dur_b, 3),
            "stretch": round(dur_b / dur_a, 3),
            "envelope_correlation": round(correlation(pairs), 3),
        })

    total_a, total_b = len(samples_a) / rate_a, len(samples_b) / rate_b
    speech_a, speech_b = sum(e - s for s, e in seg_a) * frame_s, sum(e - s for s, e in seg_b) * frame_s
    common = min(len(env_a), len(env_b))
    return {
        "a": {"path": path_a, "sample_rate": rate_a, "samples": len(samples_a), "duration": round(total_a, 3)},
        "b": {"path": path_b, "sample_rate": rate_b, "samples": len(samples_b), "duration": round(total_b, 3)},
        "b_longer_by_s": round(total_b - total_a, 3),
        "b_longer_by_percent": round(100.0 * (total_b - total_a) / total_a, 1) if total_a else 0.0,
        "a_speech_s": round(speech_a, 3), "a_silence_s": round(total_a - speech_a, 3), "a_segments": len(seg_a),
        "b_speech_s": round(speech_b, 3), "b_silence_s": round(total_b - speech_b, 3), "b_segments": len(seg_b),
        "correlation_without_alignment": round(correlation(list(zip(env_a[:common], env_b[:common]))), 3),
        "correlation_aligned": round(correlation(aligned), 3),
        "segments": rows,
    }


def print_report(r):
    for name in "ab":
        x = r[name]
        print(f"{name.upper()}  {x['path']:<44} {x['sample_rate']} Hz  {x['samples']:>10,d} samples  {x['duration']:8.3f} s")
    sign = "longer" if r["b_longer_by_s"] >= 0 else "shorter"
    print(f"\nB is {abs(r['b_longer_by_s']):.3f} s {sign} than A ({r['b_longer_by_percent']:+.1f} %)")
    print(f"A: {r['a_segments']} speech segments, {r['a_speech_s']:.2f} s of speech, {r['a_silence_s']:.2f} s of silence")
    print(f"B: {r['b_segments']} speech segments, {r['b_speech_s']:.2f} s of speech, {r['b_silence_s']:.2f} s of silence")
    print(f"\nloudness envelopes: correlation {r['correlation_without_alignment']:.2f} without alignment, "
          f"{r['correlation_aligned']:.2f} after aligning B to A")
    print("\nsegment of A       in A                             in B (aligned)")
    print("  #     start      end    length        start      end    length      B/A   envelope")
    print("                                                                       correlation")
    for row in r["segments"]:
        print("  {:>2d}   {:7.2f}  {:7.2f}   {:6.2f} s      {:7.2f}  {:7.2f}   {:6.2f} s     {:4.2f}   {:6.2f}".format(
            row["n"], row["a_start"], row["a_end"], row["a_dur"],
            row["b_start"], row["b_end"], row["b_dur"], row["stretch"], row["envelope_correlation"]))
    least_alike = sorted(r["segments"], key=lambda row: row["envelope_correlation"])[:5]
    print("\nleast alike segments (listen here first): " + ", ".join(str(row["n"]) for row in least_alike))


def main():
    parser = argparse.ArgumentParser(description="Compare two WAV renderings of the same text.")
    parser.add_argument("a", help="the reference WAV")
    parser.add_argument("b", help="the WAV to compare with it")
    parser.add_argument("--json", action="store_true", help="print the comparison as JSON")
    parser.add_argument("--frame-ms", type=int, default=DEFAULT_FRAME_MS, help="loudness frame in ms (default %(default)s)")
    parser.add_argument("--threshold-db", type=float, default=DEFAULT_THRESHOLD_DB,
                        help="silence is this many dB below the loudest frame (default %(default)s)")
    parser.add_argument("--min-gap-s", type=float, default=DEFAULT_MIN_GAP_S,
                        help="a shorter silent gap does not split segments (default %(default)s)")
    parser.add_argument("--min-segment-s", type=float, default=DEFAULT_MIN_SEGMENT_S,
                        help="a shorter run of sound is not a segment (default %(default)s)")
    parser.add_argument("--band", type=float, default=DEFAULT_BAND,
                        help="how far the alignment may drift, as a fraction of the length (default %(default)s)")
    args = parser.parse_args()
    result = compare(args.a, args.b, args)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
