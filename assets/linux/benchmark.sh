#!/usr/bin/env bash
# How fast siri-ru speaks the Russian text on this machine, and whether it comes out
# right: on one core, then on more and more, and against the baseline, Apple's own
# recording of the same text.  By hand:
#
#   ./benchmark.sh                  # 1, 2, 4, ... threads, then every core
#   ./benchmark.sh 1,4,12           # these thread counts
#   ./benchmark.sh -r 3             # the best of three runs per thread count
#   ./benchmark.sh -t short.txt     # another text next to this script
#
# The binary, the `assets` folder and russian.txt must sit next to this script.  Every
# run writes russian-<threads>.wav there.  Needs bash and nothing else: the timing is
# bash's own `time`.

set -u
# a decimal point in the table, whatever the machine's language
export LC_ALL=C

usage() {
    cat <<EOF
Usage: ./benchmark.sh [THREADS] [-t TEXT] [-r RUNS]

Speaks russian.txt on one core, then on 2, 4, ... up to every core, times each run and
compares it with the baseline, Apple's own recording of the same text.

  THREADS       a list of thread counts instead, for instance 1,4,12
  -t TEXT       another text next to this script (default: russian.txt)
  -r RUNS       runs per thread count; the best one counts (default: 1)
EOF
    exit "${1:-0}"
}

text=russian.txt
runs=1
list=""
while getopts "t:r:h" opt; do
    case $opt in
        t) text=$OPTARG ;;
        r) runs=$OPTARG ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] && list=$1
[[ $runs =~ ^[0-9]+$ ]] && ((runs >= 1)) || { echo "Not a number of runs: $runs" >&2; exit 1; }

root=$(cd "$(dirname "$0")" && pwd) || exit 1
exe=$root/siri-ru
[ -x "$exe" ] || { echo "siri-ru is not next to this script." >&2; exit 1; }
[ -f "$root/$text" ] || { echo "$text is not next to this script." >&2; exit 1; }
name=${text%.*}
log=$root/benchmark.log

# Apple's own `say` of the opening of Ruslan and Lyudmila, the text in russian.txt:
# 1,328,822 samples at 24 kHz, 55.37 s.  The test suite lets ours differ by 1 percent.
baseline=1328822
rate=24000

cores=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)
[[ $cores =~ ^[0-9]+$ ]] && ((cores >= 1)) 2>/dev/null || cores=1

counts=()
if [ -z "$list" ]; then
    # one core, then 2, 4, 8, ..., then every core there is
    for ((t = 1; t < cores; t *= 2)); do counts+=("$t"); done
    counts+=("$cores")
else
    IFS=',; ' read -ra parts <<< "$list"
    for p in "${parts[@]}"; do
        [ -n "$p" ] || continue
        [[ $p =~ ^[0-9]+$ ]] && ((10#$p >= 1)) || { echo "Not a number of threads: $p (for instance \"1,4,12\")" >&2; exit 1; }
        counts+=("$((10#$p))")
    done
fi

say() {
    # say <threads> <wav>: siri-ru with the clock around it.  Prints the wall time in
    # seconds and nothing else; what siri-ru printed is shown only when it fails.
    local t
    TIMEFORMAT=%R
    t=$( { time "$exe" --threads "$1" --seed 42 -i "$root/$text" -o "$2" >/dev/null 2>"$log"; } 2>&1 )
    local code=$?
    if [ "$code" -ne 0 ]; then
        cat "$log" >&2
        echo "siri-ru failed with $1 threads." >&2
        exit 1
    fi
    rm -f "$log"
    echo "$t"
}

samples() {
    # samples <wav>: siri-ru writes a 44-byte RIFF/fmt header, then the 16-bit samples
    echo $(( ($(wc -c < "$1") - 44) / 2 ))
}

digest() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

hundredths() {
    # a/b with two decimals, rounded: 1328822 24000 -> 55.37.  Integer arithmetic only.
    local n=$(( ($1 * 100 + $2 / 2) / $2 ))
    printf '%d.%02d' $((n / 100)) $((n % 100))
}

printf 'siri-ru on %s logical processors, %s\n' "$cores" "$(uname -srm)"
printf "Text %s: Apple's own say of it is %s s long; the test suite lets ours differ by 1 percent.\n" \
    "$text" "$(hundredths "$baseline" "$rate")"
echo
printf '%8s   %11s   %7s   %10s   %13s   %s\n' threads "wall time" speed audio "vs baseline" "same audio as 1 thread"
printf '%8s   %11s   %7s   %10s   %13s   %s\n' ------- --------- ----- ----- ----------- --------------------

reference=""
all_same=1
for n in "${counts[@]}"; do
    wav=$root/$name-$n.wav
    best=""
    for ((r = 0; r < runs; r++)); do
        # TIMEFORMAT gives three decimals, 42.123 s: 42123 ms
        ms=$((10#$(say "$n" "$wav" | tr -d .)))
        [ -n "$best" ] && ((ms >= best)) || best=$ms
    done
    ((best > 0)) || best=1
    count=$(samples "$wav")
    audio=$(hundredths "$count" "$rate")                 # seconds of audio
    speed=$(hundredths "$count" $((24 * best)))          # audio seconds per second of waiting
    off=$((count - baseline))
    sign=+
    ((off < 0)) && { sign=-; off=$((-off)); }
    h=$(digest "$wav")
    same=-
    if [ -z "$reference" ]; then reference=$h
    elif [ "$h" = "$reference" ]; then same=yes
    else same=NO; all_same=0; fi
    printf '%8d   %8s s   %6sx   %7s s   %s%8s %%   %s\n' "$n" "$(hundredths "$best" 1000)" "$speed" "$audio" "$sign" \
        "$(hundredths $((off * 100)) "$baseline")" "$same"
done

echo
if ((all_same)); then echo "Every run made the same audio as on one thread, sample for sample."
else echo "NOT every run made the audio of one thread: something is wrong."; fi
if [ -f "$root/assets/stress-ru.txt" ]; then
    echo "Stress dictionary assets/stress-ru.txt is there, so the stress is Apple's for the words it has."
else
    echo "No assets/stress-ru.txt: the stress comes from the overrides and from suffix rules, which are often wrong."
fi
