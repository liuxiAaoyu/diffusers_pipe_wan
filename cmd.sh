# 设置环境
export NCCL_SOCKET_IFNAME=bond0                # 使用 bond0
export NCCL_SOCKET_PORT_RANGE=50000-50100      # 固定端口段
export NCCL_IB_DISABLE=1                       # 没 IB 时关掉
export NCCL_DEBUG=INFO

# 运行
# mpirun -np 8 -pernode \
#   --allow-run-as-root \
#   -hostfile hostfile \
#   -mca btl_tcp_if_include bond0 \
#   -x NCCL_SOCKET_IFNAME \
#   -x NCCL_DEBUG \
#   -x NCCL_SOCKET_PORT_RANGE \
#   ./nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g 1 -c 0

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

mpirun -hostfile hostfile \
       -x NCCL_SOCKET_IFNAME=bond0 \
       -x NCCL_SOCKET_PORT_RANGE=50000-50100 \
       -x NCCL_IB_DISABLE=1 \
       -x LD_LIBRARY_PATH \
       ./nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g 1


mpirun -np 8 \
  -H 10.10.60.6:4,10.10.60.7:4 \
  --allow-run-as-root \
  -bind-to none -map-by slot \
  -mca btl_tcp_if_include eth0 \
  -x NCCL_SOCKET_IFNAME=eth0 \
  -x NCCL_DEBUG=INFO \
  ./build/all_reduce_perf -b 8M -e 512M -f 2 -g 1