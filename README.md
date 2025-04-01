# Occult-MoE

Source code for paper "Occult: Optimizing Collaborative Communication across Experts for Accelerated Parallel MoE Training and Inference"

## Overview

We present Occult, an algorithm-system co-design solution for communication-efficient expert parallelism. 
- We merge the token replicas transmitted to the same GPU into a single one to reduce all-to-all communication volume, together with a refactored matrix multiplication kernel tailored for this communication strategy to diminish unnecessary memory footprint.
- We reschedule the expert placement in expert parallelism using a profiling dataset, aiming at clustering the frequently co-activated experts to boost the efficient all-to-all communication.
- Occult can be integrated to both training and inference for MoE-based LLMs to achieve wall-clock speedup under heavy workloads.

## Experiments

We examine the expert-parallelized training with 8- and 16- way expert parallelism using Occult, along with the evaluations on downstream tasks to validate the effectiveness of collaboration pruning.

### 8-way expert parallelism (1 node)

Devices: 8 x NVIDIA A6000 Ada

#### Latency Analysis



#### Performance Analysis



### 16-way expert parallelism (2 nodes)

Devices: 2 x 8 x NVIDIA A6000 Ada

#### Latency Analysis

#### Performance Analysis
