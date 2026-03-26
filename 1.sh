#!/bin/bash

# ================= 核心配置参数 (Configuration) =================
CHECK_INTERVAL=60       # 每次轮询的间隔时间，单位：秒 (60秒 = 1分钟)
IDLE_THRESHOLD=1200     # 目标空闲时间阈值，单位：秒 (20分钟 * 60秒 = 1200秒)
GPU_ID=0                # 你要监控的目标 GPU 序号 (根据你的命令推断为 0)
MEM_THRESHOLD=500       # 显存判定阈值，单位：MB。显存占用低于此值才视为 "完全空闲"

# ================= 内部状态变量 (State Variable) =================
IDLE_TIMER=0            # 记录连续空闲的时间累加器 (Internal Timer)

echo ">>> 开始监控 GPU $GPU_ID..."
echo ">>> 目标触发条件: 连续空闲达到 20 分钟。"

# 进入无限循环 (Infinite Loop)
while true; do
    # 1. 提取当前 GPU 的显存占用数值 (单位：MB)
    # 使用 --query-gpu 接口，并限制输出格式为纯数字 (noheader, nounits)
    USED_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU_ID)

    # 2. 核心逻辑判断 (Logic Evaluation)
    if [ "$USED_MEM" -lt "$MEM_THRESHOLD" ]; then
        # 状态：空闲。累加计时器
        IDLE_TIMER=$((IDLE_TIMER + CHECK_INTERVAL))
        echo "[$(date +'%H:%M:%S')] GPU-$GPU_ID 空闲中 (已用显存: ${USED_MEM} MB)。连续空闲: $((IDLE_TIMER / 60)) 分钟。"
        
        # 检查是否满足 20 分钟的阈值条件
        if [ "$IDLE_TIMER" -ge "$IDLE_THRESHOLD" ]; then
            echo "[$(date +'%H:%M:%S')] 达到 20 分钟空闲阈值！正在触发抢占命令..."
            
            # --- 执行你的目标命令 ---
            ./kk 12 0.5 0 0.5
            # ------------------------
            
            # 机制说明：由于 ./kk 命令会在前台运行并持续占用半小时 (0.5h)，
            # 这个 Bash 脚本会在这里 "阻塞 (Block)"，直到 ./kk 执行完毕退出。
            # 退出后，说明你已经释放了显卡，我们需要重置计时器，重新开始新一轮的监控。
            echo "[$(date +'%H:%M:%S')] 抢占命令 ./kk 周期结束，重置监控计时器。"
            IDLE_TIMER=0
        fi
    else
        # 状态：被占用。只要发现显存超标，立刻将之前积累的空闲时间清零
        if [ "$IDLE_TIMER" -gt 0 ]; then
            echo "[$(date +'%H:%M:%S')] 检测到 GPU-$GPU_ID 被占用 (已用显存: ${USED_MEM} MB)，空闲计时器归零。"
        fi
        IDLE_TIMER=0
    fi

    # 3. 线程休眠 (Sleep)
    # 暂停 CHECK_INTERVAL 秒后，再进入下一次 while 循环，避免高频轮询消耗 CPU 资源
    sleep $CHECK_INTERVAL
done