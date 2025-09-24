# ① 省显存
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ② 单机不需要 IB，但需要 GPU-to-GPU P2P
# unset NCCL_P2P_DISABLE                      # 确认它没有被设成 1
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=NVL 
export NCCL_IB_DISABLE=0                     # 关掉 InfiniBand / RoCE 探测
# export NCCL_SOCKET_IFNAME=bond0 # 避免 NCCL 超时, 单机环境可以让它只在 loopback 上建 TCP socket，少报 WARNING。

# 2. 给 NCCL 固定端口（避开随机高位）
export NCCL_SOCKET_PORT_RANGE=50000-50100
# export NCCL_P2P_LEVEL=NVL # 提升带宽, 只让 NCCL 用 NVLink（若有）；没有 NVLink 会自动退 PCIe，不影响稳定性。
# export NCCL_DEBUG=INFO # 更好 Error 堆栈, 打印通信拓扑和错误位置，平时关掉省日志空间。


# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64
# export CPLUS_INCLUDE_PATH=$CPLUS_INCLUDE_PATH:/usr/local/cuda/include/
# export PATH=$PATH:/usr/local/cuda/bin
# export C_INCLUDE_PATH=$C_INCLUDE_PATH:/usr/local/cuda/include/
# echo "$LD_LIBRARY_PATH"
# echo "$CPLUS_INCLUDE_PATH"
# echo "$PATH"
# echo "$C_INCLUDE_PATH"


# ③ 启动 DeepSpeed
deepspeed \
  --hostfile=hostfile \
  --master_addr=10.10.60.40 \
  --num_nodes=2 \
  train_fun_inpainting_ref.py \
  --deepspeed \
  --config /GPFS/xy/code/_train/diffusion-pipe/examples/wan_fun_inpainting_ref.toml \
  --regenerate_cache