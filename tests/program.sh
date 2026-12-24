#!/usr/bin/env bash
# The programs as a user runs them: output, exit codes and messages.
#   program.sh matmul matmul_wrong matmul_lazy probe mpiexec [mpiexec options ...] -n
set -u
matmul=$1
wrong=$2
lazy=$3
probe=$4
shift 4
launch=("$@")

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
failures=0

fail() {
    echo "FAILED: $*" >&2
    failures=$((failures + 1))
}

# run PROCESSES PROGRAM ARGS...: sets $status, leaves $work/out and $work/err
# On a GitHub machine this test once did not end, and the cause is not known. So a start that
# hangs is killed and tried once more. If that hangs too, the test fails and says so.
run() {
    local processes=$1 try
    shift
    for try in 1 2; do
        timeout --kill-after=2 25 "${launch[@]}" "$processes" "$@" >"$work/out" 2>"$work/err"
        status=$?
        [ "$status" -eq 124 ] || [ "$status" -eq 137 ] || return 0
        echo "no end after 25 seconds, try $try: $processes $*" >&2
    done
}

# refused PROCESSES WORD PROGRAM ARGS...: exit code 2 and one message that contains WORD
refused() {
    local processes=$1 word=$2 program=$3
    shift 3
    run "$processes" "$program" "$@"
    local name
    name=$(basename "$program")
    [ "$status" -eq 2 ] || fail "$name $*: exit code $status, expected 2"
    [ "$(grep -ac "^$name: " "$work/err")" -eq 1 ] || fail "$name $*: expected one message"
    grep -a "^$name: " "$work/err" | grep -qF -- "$word" || fail "$name $*: message lacks '$word'"
    [ ! -s "$work/out" ] || fail "$name $*: wrote to stdout"
}

refused 4 "--size" "$matmul" --split rows --size 0
refused 4 "12abc" "$matmul" --split rows --size 12abc
refused 4 "spiral" "$matmul" --split spiral --size 8
refused 2 "square" "$matmul" --split cannon --size 8
refused 2 "serial" "$matmul" --split serial --size 8
refused 2 "--prepare" "$matmul" --split summa --size 8 --prepare once
refused 2 "twice" "$matmul" --split rows --size 8 --prepare twice
refused 2 "busy or cached" "$probe" pingpong
refused 2 "--size" "$probe" busy
refused 4 "--size" "$probe" busy --size 3
refused 2 "--size" "$probe" cached --size 8

# The CSV: header, one line per timed repeat, the fields that do not depend on the clock.
header=split,kernel,prepare,rows,inner,cols,processes,grid,repeat,seconds
header=$header,mean_prepare,mean_multiply,max_compute,bytes,check
number='[0-9]+\.[0-9]+'
# csv PROCESSES START BYTES CHECK ARGS...
csv() {
    local processes=$1 start=$2 bytes=$3 check=$4
    shift 4
    run "$processes" "$matmul" "$@" --csv
    [ "$status" -eq 0 ] || fail "matmul $*: exit code $status"
    [ "$(head -n 1 "$work/out")" = "$header" ] || fail "matmul $*: header"
    [ "$(wc -l <"$work/out")" -eq 3 ] || fail "matmul $*: expected 2 lines of results"
    for repeat in 1 2; do
        grep -qE "^$start,$repeat,$number,$number,$number,$number,$bytes,$check\$" "$work/out" ||
            fail "matmul $*: no line for repeat $repeat: $(tail -n 1 "$work/out")"
    done
    # From the end: check, bytes, max compute, mean multiply, mean prepare, seconds. The
    # means are rounded to 9 digits, hence the tolerance.
    awk -F, 'NR > 1 { mean = $(NF-4) + $(NF-3)
                      if (!(0 < mean && mean <= $(NF-2) + 1e-8 && $(NF-2) <= $(NF-5))) bad = 1 }
             END { exit bad }' "$work/out" ||
        fail "matmul $*: not 0 < mean compute <= max compute <= seconds"
}
# 8 bytes x 64^2 x (4-1) x (1 + 2/4); 64 columns need no padding for any register width.
csv 4 rows,packed,once,64,64,64,4,- 147456 ok --split rows --size 64 --repeat 2 --check
csv 4 rows,packed,each,64,64,64,4,- 147456 ok \
    --split rows --prepare each --size 64 --repeat 2 --check
# 8 bytes x 64^2 x (3 x 3/4 + 2)
csv 4 summa,packed,-,64,64,64,4,2x2 139264 ok --split summa --size 64 --repeat 2 --check
# 8 bytes x 64^2 x (3 x 3/4 + 2 + 1)
csv 4 cannon,ordered,-,64,64,64,4,2x2 172032 ok \
    --split cannon --kernel ordered --size 64 --repeat 2 --check
csv 1 serial,textbook,-,5,6,7,1,- 0 - \
    --split serial --kernel textbook --rows 5 --inner 6 --cols 7 --repeat 2 --warmup 0
csv 3 demand,packed,each,40,30,20,3,- '[0-9]+' ok \
    --split demand --prepare each --rows 40 --inner 30 --cols 20 --repeat 2 --check

# Without a split there is little to do but compute. The textbook kernel has nothing to
# prepare: nearly all of the time is multiplying.
run 1 "$matmul" --split serial --kernel textbook --size 200 --repeat 1 --csv
awk -F, 'NR == 2 { seen = $(NF-3) > 0.5 * $(NF-5) && $(NF-4) < 0.1 * $(NF-5) }
         END { exit !seen }' "$work/out" ||
    fail "serial: multiplying is not most of the total: $(tail -n 1 "$work/out")"

run 2 "$matmul" --split summa --size 16
[ "$status" -eq 0 ] || fail "text output: exit code $status"
grep -q '^summa split, packed kernel, prepare -, ' "$work/out" || fail "text output: heading"
[ "$(grep -c '^repeat [0-9]: .*mean prepare .*mean multiply .*check -$' "$work/out")" -eq 3 ] ||
    fail "text output: 3 repeats"

# A wrong product: message, exit code 1, no result line.
run 3 "$wrong" --split rows --size 16 --check --csv
[ "$status" -eq 1 ] || fail "wrong product: exit code $status, expected 1"
grep -q "wrong product" "$work/err" || fail "wrong product: no message"
[ "$(wc -l <"$work/out")" -eq 1 ] || fail "wrong product: a result line was printed"

# Right in repeat 1, nothing written in repeat 2: that must not pass with the c of before.
run 2 "$lazy" --split rows --size 16 --warmup 0 --repeat 2 --check --csv
[ "$status" -eq 1 ] || fail "lazy product: exit code $status, expected 1"
grep -q "wrong product from the rows split in repeat 2" "$work/err" ||
    fail "lazy product: no message for repeat 2"
[ "$(wc -l <"$work/out")" -eq 2 ] || fail "lazy product: expected the line of repeat 1 only"

# probe KIND ARGS...: 3 processes, 2 repeats, one speed for each
probe() {
    local kind=$1
    shift
    run 3 "$probe" "$kind" "$@" --repeat 2 --csv
    [ "$status" -eq 0 ] || fail "probe $kind: exit code $status"
    [ "$(head -n 1 "$work/out")" = kind,processes,rank,repeat,gflops ] || fail "$kind: header"
    [ "$(wc -l <"$work/out")" -eq 7 ] || fail "probe $kind: expected 6 lines of results"
    for rank in 0 1 2; do
        for repeat in 1 2; do
            grep -qE "^$kind,3,$rank,$repeat,$number\$" "$work/out" ||
                fail "probe $kind: no line for rank $rank repeat $repeat"
        done
    done
    awk -F, 'NR > 1 && !($5 > 0 && $5 < 1000) { bad = 1 } END { exit bad }' "$work/out" ||
        fail "probe $kind: speeds out of range"
}
probe busy --size 48
probe cached

[ "$failures" -eq 0 ]
