#!/bin/bash

# ================= 基础配置 =================
CHECK_INTERVAL=60              # 每次轮询间隔（秒）
IDLE_THRESHOLD=1200            # 连续空闲阈值（秒）= 20 分钟
GPU_ID=0                       # 目标 GPU 编号

# 空闲判定条件
GPU_UTIL_THRESHOLD=10          # GPU 利用率低于 10% 视为基本空闲
MIN_FREE_MEM_MB=2000           # 至少要有这么多可用显存才考虑启动（防止太小）
RECHECK_BEFORE_RUN=10          # 启动前再次确认等待秒数

# 动态显存占用比例
MEM_PERCENT=40                 # 取当前可用显存的 40%

# 抢占程序参数
KK_SOURCE="kk.cu"
KK_BINARY="kk"
KK_UTILIZATION="0.5"
KK_GPU_ID="0"
KK_OCCUPY_HOURS="0.5"

# 日志文件
MONITOR_LOG="gpu.log"
COMPILE_LOG="kk_compile.log"
RUN_LOG="kk_run.log"
LOCK_FILE=".kk_running.lock"
KK_PID_FILE=".kk_running.pid"
# run-with-gpu.sh creates this file while an experiment is active.  A file is
# used so it is visible even when this monitor is sleeping or waiting for kk.
PAUSE_FILE=".gpu_experiment_running"

# ================= 状态变量 =================
IDLE_TIMER=0

# ================= 初始化 =================
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

log_monitor() {
    echo "[$(date +'%F %T')] $*" | tee -a "$MONITOR_LOG"
}

log_compile() {
    echo "[$(date +'%F %T')] $*" | tee -a "$COMPILE_LOG"
}

cleanup() {
    stop_kk "守护脚本退出"
    rm -f "$LOCK_FILE"
    log_monitor "收到退出信号，清理锁文件并退出。"
    exit 0
}

trap cleanup INT TERM

echo ">>> 开始监控 GPU $GPU_ID..."
echo ">>> 目标触发条件: 连续空闲达到 $((IDLE_THRESHOLD / 60)) 分钟。"
echo ">>> 启动时将动态申请当前可用显存的 ${MEM_PERCENT}%"
echo ">>> 工作目录: $SCRIPT_DIR"

# ================= 获取 GPU 状态 =================
get_gpu_status() {
    local query_output
    query_output=$(nvidia-smi \
        --query-gpu=memory.used,memory.free,utilization.gpu \
        --format=csv,noheader,nounits \
        -i "$GPU_ID" 2>/dev/null)

    if [ -z "$query_output" ]; then
        return 1
    fi

    USED_MEM=$(echo "$query_output" | awk -F',' '{gsub(/ /,"",$1); print $1}')
    FREE_MEM=$(echo "$query_output" | awk -F',' '{gsub(/ /,"",$2); print $2}')
    GPU_UTIL=$(echo "$query_output" | awk -F',' '{gsub(/ /,"",$3); print $3}')

    if ! [[ "$USED_MEM" =~ ^[0-9]+$ && "$FREE_MEM" =~ ^[0-9]+$ && "$GPU_UTIL" =~ ^[0-9]+$ ]]; then
        return 1
    fi

    return 0
}

# ================= 检查是否已有计算进程 =================
has_compute_process() {
    local pids
    pids=$(nvidia-smi \
        --query-compute-apps=pid \
        --format=csv,noheader,nounits \
        -i "$GPU_ID" 2>/dev/null | sed '/^[[:space:]]*$/d')

    [ -n "$pids" ]
}

# An experiment has priority over the keep-alive workload.  If its wrapper
# crashed, remove the stale marker so keep-alive is not disabled forever.
experiment_is_running() {
    if [ ! -f "$PAUSE_FILE" ]; then
        return 1
    fi

    local experiment_pid
    experiment_pid=$(head -n 1 "$PAUSE_FILE" 2>/dev/null)
    if [[ "$experiment_pid" =~ ^[0-9]+$ ]] && kill -0 "$experiment_pid" 2>/dev/null; then
        return 0
    fi

    rm -f "$PAUSE_FILE"
    log_monitor "发现过期的实验暂停标记，已自动清理。"
    return 1
}

stop_kk() {
    local reason="$1"
    local kk_pid

    [ -f "$KK_PID_FILE" ] || return 0
    kk_pid=$(head -n 1 "$KK_PID_FILE" 2>/dev/null)
    if [[ "$kk_pid" =~ ^[0-9]+$ ]] && kill -0 "$kk_pid" 2>/dev/null; then
        log_monitor "$reason：停止保活进程 kk (PID=$kk_pid)。"
        kill -TERM "$kk_pid" 2>/dev/null || true

        local attempt
        for attempt in {1..25}; do
            kill -0 "$kk_pid" 2>/dev/null || break
            sleep 0.2
        done
        if kill -0 "$kk_pid" 2>/dev/null; then
            log_monitor "kk 未在 5 秒内退出，发送 SIGKILL。"
            kill -KILL "$kk_pid" 2>/dev/null || true
        fi
    fi

    rm -f "$KK_PID_FILE" "$LOCK_FILE"
}

# ================= 编译 kk =================
compile_kk() {
    log_compile "开始编译 $KK_SOURCE ..."

    if [ ! -f "$KK_SOURCE" ]; then
        log_compile "错误: 源文件 $KK_SOURCE 不存在。"
        return 1
    fi

    if ! command -v nvcc >/dev/null 2>&1; then
        log_compile "错误: 未找到 nvcc，请先安装/配置 CUDA。"
        return 1
    fi

    nvcc "$KK_SOURCE" -O2 -o "$KK_BINARY" >> "$COMPILE_LOG" 2>&1
    local compile_exit_code=$?

    if [ "$compile_exit_code" -ne 0 ]; then
        log_compile "编译失败，退出码: $compile_exit_code"
        return 1
    fi

    chmod +x "$KK_BINARY"
    local chmod_exit_code=$?

    if [ "$chmod_exit_code" -ne 0 ]; then
        log_compile "chmod +x 失败，退出码: $chmod_exit_code"
        return 1
    fi

    log_compile "编译成功，已生成可执行文件: $KK_BINARY"
    return 0
}

# ================= 根据当前可用显存计算 kk 第一个参数 =================
# 假设 kk 的第一个参数单位是 GB
# 计算公式：当前 free_mem(MB) * 40% / 1024
calc_kk_mem_gb() {
    local free_mb="$1"
    local mem_gb

    mem_gb=$(awk -v free_mb="$free_mb" -v percent="$MEM_PERCENT" 'BEGIN {
        val = free_mb * percent / 100 / 1024;
        if (val < 0.1) val = 0.1;
        printf "%.2f", val;
    }')

    echo "$mem_gb"
}

# ================= 启动前复查 =================
pre_run_recheck() {
    sleep "$RECHECK_BEFORE_RUN"

    if ! get_gpu_status; then
        log_monitor "启动前复查失败：无法获取 GPU 状态。"
        return 1
    fi

    if has_compute_process; then
        log_monitor "启动前复查失败：检测到 GPU-$GPU_ID 上存在 compute 进程。"
        return 1
    fi

    if [ "$FREE_MEM" -lt "$MIN_FREE_MEM_MB" ]; then
        log_monitor "启动前复查失败：当前可用显存过低（free=${FREE_MEM}MB）。"
        return 1
    fi

    if [ "$GPU_UTIL" -ge "$GPU_UTIL_THRESHOLD" ]; then
        log_monitor "启动前复查失败：GPU 利用率过高（util=${GPU_UTIL}%）。"
        return 1
    fi

    return 0
}

# ================= 执行 kk =================
run_kk() {
    if [ -f "$LOCK_FILE" ]; then
        log_monitor "检测到锁文件 $LOCK_FILE，说明已有运行实例，跳过本轮。"
        return 1
    fi

    # Covers the small race between the pre-run check and this launch.
    if experiment_is_running; then
        log_monitor "检测到实验启动标记，取消本轮保活。"
        return 1
    fi

    # 再次获取一次最新 free memory，保证取的是“当前”值
    if ! get_gpu_status; then
        log_monitor "执行前获取 GPU 状态失败。"
        return 1
    fi

    if [ "$FREE_MEM" -lt "$MIN_FREE_MEM_MB" ]; then
        log_monitor "当前可用显存不足（free=${FREE_MEM}MB < ${MIN_FREE_MEM_MB}MB），跳过本轮执行。"
        return 1
    fi

    local kk_mem_gb
    local kk_args

    kk_mem_gb=$(calc_kk_mem_gb "$FREE_MEM")
    # kk: memory(GB), occupied time(hours), GPU id, utilization.
    kk_args="${kk_mem_gb} ${KK_OCCUPY_HOURS} ${KK_GPU_ID} ${KK_UTILIZATION}"

    touch "$LOCK_FILE"

    log_monitor "当前可用显存: ${FREE_MEM}MB，取 ${MEM_PERCENT}% => ${kk_mem_gb} GB"
    log_monitor "开始执行 ./$KK_BINARY $kk_args"

    # Keep its PID so the wrapper can terminate only this disposable workload
    # before it launches an experiment.
    ./"$KK_BINARY" $kk_args >> "$RUN_LOG" 2>&1 &
    local kk_pid=$!
    echo "$kk_pid" > "$KK_PID_FILE"
    wait "$kk_pid"
    local kk_exit_code=$?

    rm -f "$KK_PID_FILE" "$LOCK_FILE"

    if [ "$kk_exit_code" -eq 0 ]; then
        log_monitor "./$KK_BINARY 正常执行结束。"
        return 0
    else
        log_monitor "./$KK_BINARY 执行失败，退出码: $kk_exit_code，请检查 $RUN_LOG"
        return 1
    fi
}

# ================= 主循环 =================
while true; do
    if experiment_is_running; then
        if [ "$IDLE_TIMER" -gt 0 ]; then
            log_monitor "实验正在运行，暂停保活并将空闲计时器归零。"
        fi
        IDLE_TIMER=0
        sleep "$CHECK_INTERVAL"
        continue
    fi

    if ! get_gpu_status; then
        log_monitor "获取 GPU-$GPU_ID 状态失败。"
        sleep "$CHECK_INTERVAL"
        continue
    fi

    if has_compute_process; then
        if [ "$IDLE_TIMER" -gt 0 ]; then
            log_monitor "检测到 GPU-$GPU_ID 上仍有 compute 进程，空闲计时器归零。"
        fi
        IDLE_TIMER=0
        sleep "$CHECK_INTERVAL"
        continue
    fi

    if [ "$FREE_MEM" -ge "$MIN_FREE_MEM_MB" ] && [ "$GPU_UTIL" -lt "$GPU_UTIL_THRESHOLD" ]; then
        IDLE_TIMER=$((IDLE_TIMER + CHECK_INTERVAL))
        log_monitor "GPU-$GPU_ID 空闲中 (used=${USED_MEM}MB, free=${FREE_MEM}MB, util=${GPU_UTIL}%)，连续空闲: $((IDLE_TIMER / 60)) 分钟。"

        if [ "$IDLE_TIMER" -ge "$IDLE_THRESHOLD" ]; then
            log_monitor "达到空闲阈值，开始自动编译并尝试执行抢占程序。"

            compile_kk
            COMPILE_STATUS=$?

            if [ "$COMPILE_STATUS" -ne 0 ]; then
                log_monitor "自动编译失败，本轮不执行 ./$KK_BINARY，请检查 $COMPILE_LOG"
                IDLE_TIMER=0
                sleep "$CHECK_INTERVAL"
                continue
            fi

            if ! pre_run_recheck; then
                log_monitor "二次确认未通过，本轮放弃执行。"
                IDLE_TIMER=0
                sleep "$CHECK_INTERVAL"
                continue
            fi

            run_kk
            log_monitor "本轮抢占流程结束，重置监控计时器。"
            IDLE_TIMER=0
        fi
    else
        if [ "$IDLE_TIMER" -gt 0 ]; then
            log_monitor "GPU-$GPU_ID 不满足空闲条件 (used=${USED_MEM}MB, free=${FREE_MEM}MB, util=${GPU_UTIL}%)，空闲计时器归零。"
        fi
        IDLE_TIMER=0
    fi

    sleep "$CHECK_INTERVAL"
done
