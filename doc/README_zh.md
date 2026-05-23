<br/>
<p align="center">
  <h1 align="center">MultiPLY：3D 世界中的多感官以物体为中心的具身大语言模型</h1>
  <p align="center">
    <a href="https://evelinehong.github.io">Yining Hong</a>,
    Zishuo Zheng,
    <a href="https://peihaochen.github.io">Peihao Chen</a>,
    <a href="https://wangyian-me.github.io/">Yian Wang</a>,
    <a href="https://senfu.github.io/">Junyan Li</a>,
    <a href="https://people.csail.mit.edu/ganchuang">Chuang Gan</a>
  </p>
  <p align="center">
    <a href='https://arxiv.org/abs/2401.08577'>
      <img src='https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red' alt='Paper PDF'>
    </a>
    <a href='https://vis-www.cs.umass.edu/multiply/' style='padding-left: 0.5rem;'>
      <img src='https://img.shields.io/badge/Project-Page-blue?style=flat&logo=Google%20chrome&logoColor=blue' alt='Project Page'>
    </a>
  </p>
  <p align="center">
    <img src="../figs/teaser.png" alt="Logo" width="80%">
  </p>
</p>

MultiPLY 是一个 <strong>多感官具身</strong> 大语言模型，它能够主动与 3D 环境中的物体进行交互，并动态地收集这些物体的多感官信息。它可以将多感官交互数据（包括视觉、音频、触觉和热感信息）融入大语言模型中，从而建立起词语、动作与感知之间的关联。

## 方法
  <p align="center">
    <img src="../figs/method.png" alt="Logo" width="80%">
  </p>

我们首先将场景编码为一种抽象的以物体为中心的表示，而物体的多感官细节只有在智能体执行动作并与其交互时才能被揭示。我们设计了一组动作 token 来表示智能体与环境交互的动作。交互的结果通过状态 token 被重新追加回大语言模型（LLM）中。

## 环境要求
待补充（TODO）

## 训练
我们采用 FSDP 训练。在不同的集群上可能会有所差异。在所使用的集群上的一个示例如下：
```
RANDOM=$$
DIV=1000
OFFSET=24000
MASTER_PORT=$(($RANDOM%$DIV+$OFFSET))
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=true
NODE_RANK=${SLURM_PROCID}

SLURM=${SLURM_NODELIST:0:3}
ip=${SLURM}${SLURM_NODELIST:4:2}

# 运行训练脚本
NUM_GPUS_PER_NODE=${1:-8}
echo $NUM_GPUS_PER_NODE

NUM_NODES=${2:-1}
CMD="torchrun --nnodes=$NUM_NODES --nproc_per_node=$NUM_GPUS_PER_NODE --master_addr=$ip --node_rank=$NODE_RANK"

$CMD \
fsdp_train.py --folder retrieval_attention3 --num_epochs=1000
```

## 数据集构建
待补充（TODO）

## 引用
```
@article{multiply,
 author = {Hong, Yining and Zheng, Zishuo and Chen, Peihao and Wang, Yian and Li, Junyan and Chen, Zhenfang and Gan, Chuang},
 title = {MultiPLY: A Multisensory Object-Centric Embodied Large Language Model in 3D World},
 journal = {arXiv},
 year = {2024},
} 
```
