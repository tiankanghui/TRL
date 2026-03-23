# rlaunch \
#     --gpu=8 \
#     --cpu=128 \
#     --memory=1200000 \
#     --charged-group=ptdata_gpu \
#     --private-machine=yes \
#     --image registry.h.pjlab.org.cn/ailab-ptdata-ptdata_gpu/tiankh:vllm-openai-nightly \
#     --mount=gpfs://gpfs1/tiankanghui:/mnt/shared-storage-user/tiankanghui \
#     --mount=gpfs://gpfs1/yanziang:/mnt/shared-storage-user/yanziang \
#     --mount=gpfs://gpfs1/heyinan:/mnt/shared-storage-user/heyinan \
#     --mount=gpfs://gpfs1/video-shared:/mnt/shared-storage-user/video-shared \
#     --mount=gpfs://gpfs1/chensitao:/mnt/shared-storage-user/chensitao \
#     --mount=gpfs://gpfs2/sfteval:/mnt/shared-storage-gpfs2/sfteval \
#     --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
#     --custom-resources brainpp.cn/fuse=1 \
#     --entrypoint="" \
#     -- bash
rlaunch \
    --gpu=4 \
    --cpu=64 \
    --memory=600000 \
    --charged-group=ptdata_gpu \
    --private-machine=yes \
    --image registry.h.pjlab.org.cn/ailab-video-video_gpu/ynhe:internvl-sft-codec \
    --mount=gpfs://gpfs1/tiankanghui:/mnt/shared-storage-user/tiankanghui \
    --mount=gpfs://gpfs1/yanziang:/mnt/shared-storage-user/yanziang \
    --mount=gpfs://gpfs1/heyinan:/mnt/shared-storage-user/heyinan \
    --mount=gpfs://gpfs1/video-shared:/mnt/shared-storage-user/video-shared \
    --mount=gpfs://gpfs1/chensitao:/mnt/shared-storage-user/chensitao \
    --mount=gpfs://gpfs2/sfteval:/mnt/shared-storage-gpfs2/sfteval \
    --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
    --custom-resources brainpp.cn/fuse=1 \
    -- bash

# rlaunch \
#     --gpu=8 \
#     --cpu=128 \
#     --memory=1200000 \
#     --charged-group=ptdata_gpu \
#     --private-machine=yes \
#     --image registry.h.pjlab.org.cn/ailab-video-video_gpu/ynhe:internvl-sft-codec \
#     --mount=gpfs://gpfs1/tiankanghui:/mnt/shared-storage-user/tiankanghui \
#     --mount=gpfs://gpfs1/yanziang:/mnt/shared-storage-user/yanziang \
#     --mount=gpfs://gpfs1/heyinan:/mnt/shared-storage-user/heyinan \
#     --mount=gpfs://gpfs1/video-shared:/mnt/shared-storage-user/video-shared \
#     --mount=gpfs://gpfs1/chensitao:/mnt/shared-storage-user/chensitao \
#     --mount=gpfs://gpfs2/sfteval:/mnt/shared-storage-gpfs2/sfteval \
#     --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
#     --custom-resources brainpp.cn/fuse=1 \
#     -- bash
# vllm serve /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots/b7ca741b86de18df552fd2cc952861e04621a4bd --port 8000 --tensor-parallel-size 4 --max-model-len 262144 --reasoning-parser qwen3
# /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a