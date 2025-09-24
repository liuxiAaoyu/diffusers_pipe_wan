# ① 省显存
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ② 单机不需要 IB，但需要 GPU-to-GPU P2P
# unset NCCL_P2P_DISABLE                      # 确认它没有被设成 1
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0                     # 关掉 InfiniBand / RoCE 探测
# export NCCL_SOCKET_IFNAME=lo # 避免 NCCL 超时, 单机环境可以让它只在 loopback 上建 TCP socket，少报 WARNING。
# export NCCL_P2P_LEVEL=NVL # 提升带宽, 只让 NCCL 用 NVLink（若有）；没有 NVLink 会自动退 PCIe，不影响稳定性。
# export NCCL_DEBUG=INFO # 更好 Error 堆栈, 打印通信拓扑和错误位置，平时关掉省日志空间。

# # ③ 启动 DeepSpeed
# deepspeed \
#   --include localhost:0,1,2,3,5,7 \
#   train_xy.py \
#   --master_port 29509 \
#   --deepspeed \
#   --config examples/magref_wan_14b_2.toml \
#   --regenerate_cache



deepspeed \
  --include localhost:0,1,2,5 \
  train_fun_inpainting_ref.py \
  --master_port 29510 \
  --deepspeed \
  --config /GPFS/xy/code/_train/diffusion-pipe/examples/wan_fun_inpainting_ref.toml \
  --regenerate_cache
