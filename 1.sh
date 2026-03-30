#!/bin/bash

# ================= 核心配置参数 (Configuration) =================
CHECK_INTERVAL=60       # 每次轮询的间隔时间，单位：秒
IDLE_THRESHOLD=1200     # 连续空闲阈值，单位：秒（20分钟）
GPU_ID=0                # 目标 GPU 序号
MEM_THRESHOLD=500       # 显存阈值，低于此值视为空闲

# 抢占程序参数
KK_SOURCE="kk.cu"
KK_BINARY="kk"
KK_ARGS="12 0.5 0 0.5"

# 日志文件
MONITOR_LOG="gpu.log"
COMPILE_LOG="kk_compile.log"
RUN_LOG="kk_run.log"

# ================= 内部状态变量 (State Variable) =================
IDLE_TIMER=0

# 切换到脚本所在目录，避免相对路径出错
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

echo ">>> 开始监控 GPU $GPU_ID..."
echo ">>> 目标触发条件: 连续空闲达到 20 分钟。"
echo ">>> 工作目录: $SCRIPT_DIR"

# ================= 函数：编译 kk =================
compile_kk() {
    echo "[$(date +'%F %T')] 开始编译 $KK_SOURCE ..." | tee -a "$COMPILE_LOG"

    if [ ! -f "$KK_SOURCE" ]; then
        echo "[$(date +'%F %T')] 错误: 源文件 $KK_SOURCE 不存在。" | tee -a "$COMPILE_LOG"
        return 1
    fi

    if ! command -v nvcc >/dev/null 2>&1; then
        echo "[$(date +'%F %T')] 错误: 未找到 nvcc，请先安装/配置 CUDA。" | tee -a "$COMPILE_LOG"
        return 1
    fi

    # 执行编译
    nvcc "$KK_SOURCE" -o "$KK_BINARY" >> "$COMPILE_LOG" 2>&1
    local compile_exit_code=$?

    if [ "$compile_exit_code" -ne 0 ]; then
        echo "[$(date +'%F %T')] 编译失败，退出码: $compile_exit_code" | tee -a "$COMPILE_LOG"
        return 1
    fi

    chmod +x "$KK_BINARY"
    local chmod_exit_code=$?

    if [ "$chmod_exit_code" -ne 0 ]; then
        echo "[$(date +'%F %T')] chmod +x 失败，退出码: $chmod_exit_code" | tee -a "$COMPILE_LOG"
        return 1
    fi

    echo "[$(date +'%F %T')] 编译成功，已生成可执行文件: $KK_BINARY" | tee -a "$COMPILE_LOG"
    return 0
}

# ================= 主循环 =================
while true; do
    # 1. 获取显存占用
    USED_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID" 2>/dev/null)

    # 防止 nvidia-smi 执行失败或输出非数字
    if ! [[ "$USED_MEM" =~ ^[0-9]+$ ]]; then
        echo "[$(date +'%H:%M:%S')] 获取 GPU-$GPU_ID 显存失败，USED_MEM='$USED_MEM'" | tee -a "$MONITOR_LOG"
        sleep "$CHECK_INTERVAL"
        continue
    fi

    # 2. 判断是否空闲
    if [ "$USED_MEM" -lt "$MEM_THRESHOLD" ]; then
        IDLE_TIMER=$((IDLE_TIMER + CHECK_INTERVAL))
        echo "[$(date +'%H:%M:%S')] GPU-$GPU_ID 空闲中 (已用显存: ${USED_MEM} MB)。连续空闲: $((IDLE_TIMER / 60)) 分钟。" | tee -a "$MONITOR_LOG"

        # 达到阈值，开始处理
        if [ "$IDLE_TIMER" -ge "$IDLE_THRESHOLD" ]; then
            echo "[$(date +'%H:%M:%S')] 达到 20 分钟空闲阈值！开始自动编译并触发抢占命令..." | tee -a "$MONITOR_LOG"

            # 先编译
            compile_kk
            COMPILE_STATUS=$?

            if [ "$COMPILE_STATUS" -ne 0 ]; then
                echo "[$(date +'%H:%M:%S')] 自动编译失败，本轮不执行 ./kk，请检查 $COMPILE_LOG" | tee -a "$MONITOR_LOG"
                IDLE_TIMER=0
                sleep "$CHECK_INTERVAL"
                continue
            fi

            # 编译成功后执行
            echo "[$(date +'%H:%M:%S')] 编译成功，开始执行 ./$KK_BINARY $KK_ARGS" | tee -a "$MONITOR_LOG"
            ./"$KK_BINARY" $KK_ARGS >> "$RUN_LOG" 2>&1
            KK_EXIT_CODE=$?

            if [ "$KK_EXIT_CODE" -eq 0 ]; then
                echo "[$(date +'%H:%M:%S')] ./kk 正常执行结束。" | tee -a "$MONITOR_LOG"
            else
                echo "[$(date +'%H:%M:%S')] ./kk 执行失败，退出码: $KK_EXIT_CODE，请检查 $RUN_LOG" | tee -a "$MONITOR_LOG"
            fi

            echo "[$(date +'%H:%M:%S')] 本轮抢占流程结束，重置监控计时器。" | tee -a "$MONITOR_LOG"
            IDLE_TIMER=0
        fi
    else
        # GPU 被占用，计时器归零
        if [ "$IDLE_TIMER" -gt 0 ]; then
            echo "[$(date +'%H:%M:%S')] 检测到 GPU-$GPU_ID 被占用 (已用显存: ${USED_MEM} MB)，空闲计时器归零。" | tee -a "$MONITOR_LOG"
        fi
        IDLE_TIMER=0
    fi

    sleep "$CHECK_INTERVAL"
done