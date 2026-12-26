#!/usr/bin/env bash
# Milestone A6: BERT-large, Nvidia's MLPerf 1.1 code against the FlashAttention authors' code.
# Both are run as published. Each needs its own image, so its own container. The plan (ROADMAP.md) only
# needs flash, on one machine: check flash, build flash, data flash, speed flash 2, train flash 5.
#
#     nvidia   nvcr.io/nvidia/pytorch:21.09-py3
#     flash    nvcr.io/nvidia/pytorch:22.04-py3
#
#     bash run_bert.sh build nvidia        install and compile the code
#     bash run_bert.sh data nvidia         prepare the data (after build; no GPU needed). The result is
#                                          the same with both versions: do it once
#     bash run_bert.sh check nvidia        is this 8-GPU machine suitable? (1 minute, needs nothing)
#     bash run_bert.sh speed nvidia [n]    n short runs (default 1): sequences per second, memory
#     bash run_bert.sh train nvidia [n]    n full runs (default 5): minutes to 72.0% accuracy
#
# Logs go to results/bert/. Summarise them with: python3 bert_results.py ../results/bert
#
# Settings (environment variables):
#     BERT_DATA=/workspace/bert_data   where the data is
#     PARTS_STEP=10    use one text chunk in 10. A run reads at most 3.2M of the 157M samples (7,100
#                      steps), so this is still 5 times what it needs. 1 = everything, as in MLPerf
#                      (~1 TB of disk)
#     JOBS             parallel processes for the data (default: from the CPUs and the memory)
#     PACK=0           1 = data also packs the code and Python packages of both versions, so that
#                      build works without GitHub or PyPI on another machine, for example in China
#     ACCUM=1          2 = two half batches per step, if 56 sequences do not fit in 40 GB.
#                      Then use it for both versions.
#     FIRST_SEED=1     seed of the first run
#     MAX_MINUTES=45   stop a run after this long: if one GPU's process crashes, the others wait for it
#                      forever. The longest published run took 23 minutes
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA=${BERT_DATA:-/workspace/bert_data}
STEP=${PARTS_STEP:-10}
SHARDS=$((4320 / STEP)) # as many samples per shard as MLPerf
ACCUM=${ACCUM:-1}
MAX_MINUTES=${MAX_MINUTES:-45}
LOGS=$HERE/../results/bert
SRC=/workspace/mlperf
CODE=/workspace/bert # the path is hardcoded in both versions

die() { echo "error: $*" >&2; exit 1; }

lookup() {
    VERSION=${1:-}
    case $VERSION in
        nvidia) REPO=training_results_v1.1 ORG=NVIDIA TORCH=1.10 CONFIG=config_DGXA100_1x8x56x1.sh
            COMMIT=ebe92f81f7a69255a3b0a907595d8be623d75ec6 ;;
        flash) REPO=training_results_v2.0 ORG=HazyResearch TORCH=1.12 CONFIG=config_DGXA100_1x8x56x1_azure.sh
            COMMIT=8437fbb78349aa3c3054aeccb1d47d2a315a80e7 ;;
        *) die "say which version: nvidia or flash" ;;
    esac
}

choose_version() {
    lookup "${1:-}"
    python -c "import torch; assert torch.__version__.startswith('$TORCH')" ||
        die "$VERSION needs PyTorch $TORCH: wrong image?"
}

download_code() { # download_code <folder>: the BERT code of $VERSION, and nothing else
    local tmp path=$ORG/benchmarks/bert/implementations/pytorch
    tmp=$(mktemp -d)
    git clone --depth 1 --filter=blob:none --sparse https://github.com/mlcommons/$REPO "$tmp/repo"
    git -C "$tmp/repo" sparse-checkout set $path
    [ "$(git -C "$tmp/repo" rev-parse HEAD)" = $COMMIT ] || die "$REPO has changed since this script was written"
    mkdir -p "$(dirname "$1")"
    mv "$tmp/repo/$path" "$1"
    rm -rf "$tmp"
}

requirements() { # requirements <code folder>: what pip must install, without the GitHub package
    grep -v '^git+' "$1/requirements.txt"
    echo "protobuf<3.21" # tensorflow 2.2 (data preparation) does not work with a recent one
    [ $VERSION = nvidia ] || printf '%s\n' einops wandb==0.12.21
}

pack() { # everything build needs from the internet, for both versions (both images have Python 3.8)
    local version dir
    for version in nvidia flash; do
        lookup $version
        dir=$DATA/offline/$version
        [ ! -e "$dir/done" ] || continue
        rm -rf "$dir"
        download_code "$dir/code"
        requirements "$dir/code" > "$dir/requirements.txt"
        pip wheel -w "$dir/wheels" -r "$dir/requirements.txt" "$(grep '^git+' "$dir/code/requirements.txt")"
        echo mlperf-logging >> "$dir/requirements.txt"
        touch "$dir/done"
    done
}

build() {
    choose_version "$1"
    local offline=$DATA/offline/$VERSION
    if [ ! -d $SRC ]; then
        if [ -e "$offline/done" ]; then cp -R "$offline/code" $SRC; else download_code $SRC; fi
    fi
    [ ! -e $CODE ] || [ -L $CODE ] || die "$CODE exists and is not ours"
    ln -sfn $SRC $CODE

    if [ -e "$offline/done" ]; then
        pip install --no-index --find-links "$offline/wheels" -r "$offline/requirements.txt"
    else
        requirements $CODE > /tmp/requirements.txt
        pip install -r /tmp/requirements.txt "$(grep '^git+' $CODE/requirements.txt)"
    fi
    if [ $VERSION = nvidia ]; then
        (cd $CODE/mhalib && python setup.py build && cp build/lib*/mhalib* ../)
    else
        local lib
        for lib in stream_attn fused_dense_lib layer_norm; do
            (cd $CODE/csrc/$lib && python setup.py install)
        done
    fi
    command -v numactl > /dev/null || { apt-get update && apt-get install -y numactl; }
    (cd $CODE && python -c "import modeling") || die "the build does not import"
    echo "== Built $VERSION"
}

data() {
    choose_version "$1"
    [ -L $CODE ] || die "run 'build $VERSION' first"
    # their converter imports a class that their code has renamed
    [ $VERSION = nvidia ] || sed -i 's/BertForPretraining/BertForPreTraining/' $CODE/convert_tf_checkpoint.py
    # the pinned gdown is too old for today's Google Drive
    pip install -U gdown "protobuf<3.21"
    if [ "${PACK:-0}" = 1 ]; then
        pack
        lookup "$1" # pack changes the version
    fi
    ((4320 % STEP == 0 && 500 % STEP == 0)) || die "PARTS_STEP must divide 4320 and 500"
    # one process holds one text chunk in memory
    local by_memory=$(($(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 8000000))
    export JOBS=${JOBS:-$(($(nproc) < by_memory ? $(nproc) : (by_memory > 0 ? by_memory : 1)))}
    export PYTHONPATH=$CODE
    # by default they start as many processes as half the CPUs of the host
    sed -i 's|^CPUS=$((CPUS / 2))$|CPUS=${JOBS}|' $CODE/input_preprocessing/{prepare_data,parallel_create_hdf5}.sh

    # Same downloads as prepare_data.sh, which has no option to use a part of the text
    mkdir -p "$DATA"/{text,phase1,download/results4}
    fetch() { [ -s "$2" ] || { gdown -O "$2.tmp" "https://drive.google.com/uc?id=$1" && mv "$2.tmp" "$2"; }; }
    fetch 1fbGClQMi2CoMv7fwrwTC5YYPooQBdcFW "$DATA/phase1/bert_config.json"
    fetch 1USK108J6hMM_d27xCHi738qBL8_BT1u1 "$DATA/phase1/vocab.txt"
    fetch 1chiTBljF0Eh1U5pKs6ureVHgSbtU8OG_ "$DATA/phase1/model.ckpt-28252.data-00000-of-00001"
    fetch 1Q47V3K3jFRkbJ2zGCrKkKk-n0fvMZsa0 "$DATA/phase1/model.ckpt-28252.index"
    fetch 1vAcVmXSLsLeQ1q7gvHnQUSth5W_f_pwv "$DATA/phase1/model.ckpt-28252.meta"
    fetch 1tmMgLwoBvbEJEHXh77sqrXYw5RpqT8R_ "$DATA/text/md5.txt"
    fetch 14xV2OUGSQDG_yDBrmbSdcDC-QGeqpfs_ "$DATA/text/results_text.tar.gz"
    [ -d "$DATA/text/results4" ] || tar -xzf "$DATA/text/results_text.tar.gz" -C "$DATA/text"
    (cd "$DATA/text/results4" && md5sum --quiet --check ../md5.txt) || die "damaged download"
    (cd "$DATA/phase1" && md5sum --check) <<< "50797acd537880bfb5a7ade80d976129  model.ckpt-28252.data-00000-of-00001"

    # evenly spaced chunks, so that the sample covers the whole dump
    local i
    for i in $(seq 0 "$STEP" 499); do
        ln -sfn "$(printf '../../text/results4/part-%05d-of-00500' "$i")" "$DATA/download/results4/"
    done
    ln -sfn ../../text/results4/eval.txt "$DATA/download/results4/eval.txt"

    echo "== $((500 / STEP)) chunks, $SHARDS shards, $JOBS processes"
    bash $CODE/input_preprocessing/prepare_data.sh --skip-download --shards $SHARDS --outputdir "$DATA"
    # their scripts carry on after an error, for example a process killed for lack of memory
    local chunks
    chunks=$(find "$DATA/hdf5/training" -name 'part-*.hdf5' | wc -l)
    [ "$chunks" -eq $((500 / STEP)) ] ||
        die "$chunks text chunks in $DATA/hdf5/training, expected $((500 / STEP)): out of memory (lower JOBS), or left from another PARTS_STEP"
    check_data
    # only these are needed for training
    (cd "$DATA" && du -shc hdf5/training-$SHARDS/hdf5_${SHARDS}_shards_varlength hdf5/eval_varlength \
        phase1/{bert_config.json,vocab.txt,model.ckpt-28252.pt})
    echo "== Data ready"
}

check_data() {
    TRAIN=$DATA/hdf5/training-$SHARDS/hdf5_${SHARDS}_shards_varlength
    local n
    n=$(find "$TRAIN" -name 'part_*.hdf5' -size +0 | wc -l)
    [ "$n" -eq $SHARDS ] || die "$n training shards in $TRAIN, expected $SHARDS"
    [ -s "$DATA/hdf5/eval_varlength/part_eval_10k.hdf5" ] || die "no evaluation data"
    [ -s "$DATA/phase1/model.ckpt-28252.pt" ] || die "no converted checkpoint"
    # samples are written in order, so a file whose last one is there is complete
    python - "$TRAIN"/part_*.hdf5 "$DATA/hdf5/eval_varlength/part_eval_10k.hdf5" << 'PY' || die "damaged data: run 'data' again"
import sys
import h5py
bad = 0
for path in sys.argv[1:]:
    try:
        with h5py.File(path, "r") as f:
            complete = len(f["input_ids"][-1]) > 0 and len(f["masked_lm_ids"][-1]) > 0
    except Exception as error:
        complete = False
        print(error)
    if not complete:
        bad += 1
        print("incomplete:", path)
sys.exit(bad > 0)
PY
}

check_machine() {
    [ "$(nvidia-smi -L | wc -l)" -eq 8 ] || die "needs 8 GPUs"
    # other programs on the GPUs would spoil the timings
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || die "the GPUs are busy"
    local shm
    shm=$(df -m /dev/shm | awk 'NR==2 {print $2}')
    # 32 loading processes, each with a few batches of about 0.5 MB; NCCL also uses some
    [ "$shm" -ge 2000 ] || die "/dev/shm has $shm MB: start the container with --shm-size=32g"
}

check() {
    choose_version "$1"
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,power.limit,temperature.gpu --format=csv
    check_machine
    nvidia-smi topo -m
    df -h /workspace /dev/shm
    free -g
    # The 8 GPUs exchange 1 GB, as in training. Over NVLink this takes well under 0.1 s.
    cat > /tmp/check_gpus.py << 'PY'
import os, time, torch
import torch.distributed as dist
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
free = torch.cuda.mem_get_info()[0] / 2**30 if hasattr(torch.cuda, "mem_get_info") else float("nan")
x = torch.ones(2**29, dtype=torch.float16, device="cuda")
for _ in range(3):
    x.fill_(1)
    torch.cuda.synchronize()
    start = time.time()
    dist.all_reduce(x)
    torch.cuda.synchronize()
    seconds = time.time() - start
assert x.min().item() == x.max().item() == 8
# each GPU must work at the same speed: the slowest one sets the pace
a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
for _ in range(100):
    b = a @ a
torch.cuda.synchronize()
start = time.time()
for _ in range(300):
    b = a @ a
torch.cuda.synchronize()
tflops = 300 * 2 * 8192**3 / (time.time() - start) / 1e12
print(f"GPU {rank}: {free:.1f} GiB free, exchange of 1 GB {seconds:.3f} s, {tflops:.0f} TFLOPS in fp16", flush=True)
PY
    python -m torch.distributed.run --nproc_per_node=8 /tmp/check_gpus.py || die "the 8 GPUs cannot work together"
    echo "== Suitable, if the exchange takes < 0.1 s and the GPUs have similar TFLOPS"
}

stop_training() { # processes left by a crash, a time limit or Ctrl-C would keep the GPUs busy
    pkill -KILL -f "$CODE/run_pretraining.py" || true
}

run() { # run <speed|train> <version> <number of runs>
    local kind=$1 count=$3
    choose_version "$2"
    [ -L $CODE ] || die "run 'build $VERSION' first"
    check_data
    check_machine
    ln -sfn "$TRAIN" /workspace/data
    ln -sfn "$TRAIN" /workspace/data_phase2
    ln -sfn "$DATA/hdf5/eval_varlength" /workspace/evaldata
    ln -sfn "$DATA/phase1" /workspace/phase1
    mkdir -p "$LOGS" /results

    cd $CODE
    # their settings; written for a shell without -u
    set +u
    # shellcheck disable=SC1090
    source ./$CONFIG
    set -u
    export GRADIENT_STEPS=$ACCUM # BATCHSIZE is divided by it, so the global batch is still 448
    # Short runs stop at a low accuracy: 3 to 5 evaluations in the 20 published logs. Do not lower
    # MAX_SAMPLES_TERMINATION instead: their loop crashes when it runs out of planned evaluations.
    # Lowering MAX_STEPS would change the learning rate.
    [ "$kind" = train ] || export TARGET_MLM_ACCURACY=0.45
    unset NAME GROUP # they turn on wandb
    export WANDB_MODE=disabled

    # their launcher ties each GPU to its CPU cores: give it this machine's
    local cpus cores nodes flags=""
    cpus=$(lscpu -p=CPU | grep -vc '^#')
    cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
    nodes=$(find /sys/devices/system/node -maxdepth 1 -name 'node[0-9]*' | wc -l)
    DGXNSOCKET=$(lscpu -p=SOCKET | grep -v '^#' | sort -u | wc -l)
    # some virtual machines show one socket per CPU
    [ "$DGXNSOCKET" -le 2 ] || DGXNSOCKET=1
    DGXSOCKETCORES=$((cores / DGXNSOCKET))
    export DGXNSOCKET DGXSOCKETCORES
    # it expects two threads per core, which virtual machines may not have
    [ "$cpus" -eq $((2 * cores)) ] || flags="'--no_hyperthreads' "
    # it also ties the memory, which containers often forbid
    if [ "$nodes" -ne "$DGXNSOCKET" ] || ! numactl --membind=0 true 2> /dev/null; then
        flags="$flags'--no_membind' "
    fi
    echo "== $cpus CPUs, $cores cores, $DGXNSOCKET socket(s), $nodes memory node(s); launcher options: ${flags:-none}"
    sed -i "s/'bind_pyt' .*\"--nsockets/'bind_pyt' $flags\"--nsockets/" run_and_time.sh

    local seed log smi start failed=0
    for seed in $(seq "${FIRST_SEED:-1}" $((${FIRST_SEED:-1} + count - 1))); do
        log=$LOGS/${kind}_${VERSION}_accum${ACCUM}_seed$seed.log
        [ ! -e "$log" ] || die "$log exists: move it, or change FIRST_SEED"
        echo "== $kind $VERSION, seed $seed"
        rm -f bert.log # their logger appends to it
        nvidia-smi --query-gpu=timestamp,index,temperature.gpu,clocks.sm,memory.used,memory.total \
            --format=csv,nounits -l 5 > "${log%.log}.gpu.csv" &
        smi=$!
        # shellcheck disable=SC2064
        trap "kill $smi 2> /dev/null || true; stop_training" EXIT
        start=$SECONDS
        SEED=$seed timeout -s KILL "${MAX_MINUTES}m" ./run_and_time.sh 2>&1 | tee "$log" || true
        kill $smi 2> /dev/null || true
        stop_training
        grep -q ':::MLLOG' "$log" || [ ! -f bert.log ] || cat bert.log >> "$log"
        # their launcher ignores crashes, so look at the log
        if ! grep -q '"run_stop"' "$log"; then
            failed=1
            [ $((SECONDS - start)) -lt $((MAX_MINUTES * 60)) ] || echo "== Stopped after $MAX_MINUTES minutes"
            ! grep -qi 'out of memory' "$log" || echo "== Out of memory: use ACCUM=2 for both versions"
            break
        fi
    done
    python "$HERE/bert_results.py" "$LOGS" || true
    [ $failed = 0 ] || die "the run did not finish: see $log"
}

case ${1:-} in
    build) build "${2:-}" ;;
    data) data "${2:-}" ;;
    check) check "${2:-}" ;;
    speed) run speed "${2:-}" "${3:-1}" ;;
    train) run train "${2:-}" "${3:-5}" ;;
    *) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | grep '^#' | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
