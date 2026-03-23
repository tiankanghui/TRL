cp /mnt/shared-storage-user/heyinan/scripts/ubuntu.sources  /etc/apt/sources.list.d/ubuntu.sources
apt update 
apt install -y libkmod2
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib:/usr/local/nvidia/lib64:$LD_LIBRARY_PATH
apt-get install -y nvidia-utils-535


cd /mnt/shared-storage-user/tiankanghui/casual_video/merge_reward/xtuner
# cd /mnt/shared-storage-user/yanziang/test_xtuner/105xtuner/xtuner
pip install -e .

pip install transformers==4.57.3
# pip install ipdb

pip install lmdeploy==0.11.1


export AWS_ACCESS_KEY_ID=0giydv1f6acxmwwsvm54
export AWS_SECRET_ACCESS_KEY=gi3l1nedpaurw6606p2g4pykhfom1zhkeumhldzc
sudo apt update 
sudo apt install -y fuse libfuse2
sudo apt install -y fuse3
mkdir -p /workspace/intern-multi-modal-h-delivery
oss_mount_src=intern-multi-modal-h-delivery
oss_mount_dst=/workspace/intern-multi-modal-h-delivery
/mnt/shared-storage-user/heyinan/tools/s3mount ${oss_mount_src} ${oss_mount_dst}  --endpoint-url http://ssd1.h.pjlab.org.cn:8060 --force-path-style
# cd /mnt/shared-storage-user/tiankanghui/casual_video/yanziang/test_xtuner/105xtuner

cd /mnt/shared-storage-user/tiankanghui/casual_video/merge_reward/glmv_reward
pip install -e .

pip install numpy==1.26.4
# pip install math-verify[antlr4_13_2]

# mkdir -p /workspace/intern-multi-modal-h-delivery/internvl_delivery/internvl3_5/pr1-counting
# mount --bind /mnt/shared-storage-gpfs2/sfteval/tiankanghui/rl-data/pr1-counting \
#             /workspace/intern-multi-modal-h-delivery/internvl_delivery/internvl3_5/pr1-counting

# mkdir -p /workspace/intern-multi-modal-h-delivery/internvl_delivery/internvl3_5/pr1-detection
# mount --bind /mnt/shared-storage-gpfs2/sfteval/tiankanghui/rl-data/pr1-detection \
#             /workspace/intern-multi-modal-h-delivery/internvl_delivery/internvl3_5/pr1-detection

# mkdir -p /workspace/intern-multi-modal-h-delivery/internvl_delivery/internvl3_5/pr1-grounding
# mount --bind /mnt/shared-storage-gpfs2/sfteval/tiankanghui/rl-data/pr1-grounding \
#             /workspace/intern-multi-modal-h-delivery/internvl_delivery/internvl3_5/pr1-grounding

# cd /mnt/shared-storage-user/tiankanghui/casual_video/merge_reward/xtuner
# 要在 vscode bash terminal 里执行cd /tmp

export AWS_ACCESS_KEY_ID=o0asnixdrdvctn7pdpjb
export AWS_SECRET_ACCESS_KEY=ul34evliiq6929jbvby3x4w1xxb6fp8xh0gqo3pg

oss_mount_src=jtx202512
oss_mount_dst=/workspace/UltraVideo-Long
mkdir -p /workspace/UltraVideo-Long
/mnt/shared-storage-user/heyinan/tools/s3mount ${oss_mount_src} ${oss_mount_dst}  --endpoint-url http://hdd1.h.pjlab.org.cn:8060 --force-path-style --prefix UltraVideo-Long/

python3 -m pip install -U "transformers"
pip install -U peft
pip install -U bitsandbytes
pip install flash-linear-attention
pip install /mnt/shared-storage-user/tiankanghui/qwen35/trl/causal_conv1d-1.6.1+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl