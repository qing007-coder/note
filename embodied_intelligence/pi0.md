# π0：VLM 理解场景，动作专家生成连续动作块

> 按本地 `vla_brain` 源码复习。主线：**SigLIP + Gemma 的视觉语言前缀，与独立 Action Expert 逐层共享注意力，用 Flow Matching 生成动作。**
> 本地动作固定 7 维，`H=50`；openpi 常将动作 padding 到 32 维，不能混记。对比见 [π0.5](pi0.5.md)。

## 1. 主流程与形状

`B`：batch；`V`：相机数；`L`：指令长度；`H`：未来动作步数；`S`：状态维度。
下面用 PaliGemma-1 原尺寸举例：视觉宽度 `1152`、语言宽度 `Dl=2048`、动作专家宽度 `De=1024`；本地也支持小配置。

```text
V 路图像，每路 [B,3,224,224]
    │ 共享 SigLIP，14×14 patch；保留空间 token，不做全局池化
    ▼
每路 [B,256,1152] → Linear projector → [B,256,2048]
    │ 多相机沿序列维拼接
    ▼
视觉 [B,V×256,2048] + 指令 embedding [B,L,2048]
    └───────── 前缀 P [B,Np,2048]，Np=V×256+L ──────────┐
                                                       │
状态 [B,S] → Linear → [B,1,1024]                         │
                                                       │
带噪动作 x_t [B,H,7] → Linear → [B,H,1024]               │
时间 t [B] → sin/cos → [B,1024] → 广播 [B,H,1024]        │
    │ 动作与时间沿通道拼接 [B,H,2048] → MLP               │
    ▼                                                  │
动作 token [B,H,1024] + 前置状态 token                   │
    └───────── 后缀 U [B,H+1,1024] ─────────────────────┤
                                                       ▼
                            Gemma + Action Expert 逐层联合注意力
                                                       │ 取最后 H 个 token
                                                       ▼
                                  [B,H,1024] → Linear → vθ [B,H,7]
```

**一次前向预测整段动作张量的生成速度；不是输出动作词表，也不是一次只预测下一步动作。** 7 维接口为 `[dx,dy,dz,roll,pitch,yaw,gripper]`。

## 2. 网络怎么接，为什么这么设计？

### 双专家：独立权重，共享注意力空间

每一层两路分别做 `Norm → Q/K/V 投影`，将 **K/V 沿 token 维拼接**；各路 Q 读取同一个 K/V 集合，再经各自 `o_proj → 残差 → MLP` 更新。

```text
P [B,Np,Dl] → Qp / Kp / Vp ─┐
                            ├─ K/V 拼接 → 两路各自做 attention
U [B,H+1,De] → Qu / Ku / Vu ─┘             → 各自投影回 Dl / De
```

两路的注意力头配置相同：Q 为 `[B,h,N,dh]`，K/V 为 `[B,hkv,N,dh]`，因此 `Dl≠De` 也能交互。**不能直接把不同宽度的隐藏向量拼起来，也不是只取 VLM 最后一层接 MLP。**

### 块注意力：谁能看谁？

下表行是 query，列是 key；`✓` 表示可见，忽略 padding。

| query \ key | 图像+文本前缀 | 状态 token | H 个动作 token |
|---|---|---|---|
| 图像+文本前缀 | ✓ | × | × |
| 状态 token | ✓ | ✓ | × |
| 动作 token | ✓ | ✓ | ✓，块内双向 |

| 设计重点 | 为什么 |
|---|---|
| 保留视觉 patch | 操作需要物体位置、局部几何等空间信息，单一全局向量容易丢细节。 |
| 预训练 VLM + 独立动作专家 | 复用视觉语言知识，用专门参数处理连续控制；动作专家更窄，也便于多轮积分。 |
| 连续动作块 + FM | 避免逐维动作分桶的量化误差，联合建模未来动作的关联和多种合理行为。 |
| 动作块双向注意力 | 整段带噪动作同时已知，可以联合修正；不需要按执行顺序做因果遮挡。 |
| 前缀不能看动作 | 同一次采样中前缀不随 `x_t,t` 改变，各层 KV 可缓存。 |

## 3. 训练与推理：记住时间方向

**这里 `t=0` 是干净动作，`t=1` 是噪声**，与 [Flow Matching 笔记](Flow_Matching.md) 的时间约定相反。

```text
训练：
示范动作 → 归一化 A [B,H,7]；采样 ε ~ N(0,I)，同形状
t [B]：Beta(1.5,1) 后映射到 [0.001,1]，广播为 [B,1,1]
x_t = (1-t)A + tε                         [B,H,7]
网络 vθ(图像,指令,状态,x_t,t)             [B,H,7]
loss = MSE(vθ, ε-A)                       标量，可屏蔽无效动作元素

推理：
图像+指令 → prefill 一次 → 每层前缀 KV
x ← 高斯噪声 [B,H,7]
重复 K 次：t=1-i/K；动作专家读取前缀 KV，预测 vθ
          x ← x - vθ/K                    Euler，Δt=-1/K
到 t=0 → 反归一化 → 动作块 [B,H,7]；默认 K=10
```

训练只抽一个 t 回归速度，无需跑完整 ODE；推理才多步积分。**H 是机器人动作块长度，K 是生成积分步数，两者不同。** 控制端通常执行一小段，再用新观测重新规划。

## 4. 八股问答

| 问题 | 精炼回答 |
|---|---|
| π0 的完整流程？ | 图像/指令构成 VLM 前缀，状态/带噪动作构成专家后缀；逐层共享注意力预测速度，再从噪声积分得到动作块。 |
| 和 OpenVLA 最大区别？ | OpenVLA 用共享 `lm_head` 自回归输出离散动作 token；π0 用独立专家迭代生成连续动作块。 |
| “双专家”是 MoE 路由吗？ | 这里按 token 类型固定分工；图像/文本走 VLM，状态/动作走专家，没有 top-k router。 |
| 为什么两路隐藏宽度可以不同？ | 各自投影到一致的 attention head 空间，联合注意力后再各自投影回原宽度。 |
| 为什么能缓存 VLM？ | 前缀不读后缀，固定观测下各层前缀 KV 不依赖当前带噪动作与生成时间。动作侧仍要每轮重算。 |
| 为什么 loss 是 ε-A，更新却用减号？ | 路径对 t 的导数是 ε-A；推理从 1 到 0，Euler 的时间步长为负。 |
| MSE 为什么还能生成多种动作？ | 回归的是依赖 `x_t,t,条件` 的速度，不是仅凭观测回归动作均值；不同初始噪声可以到达不同模式。 |
| FM 的速度是机械臂物理速度吗？ | 是整段动作张量相对“生成时间”的变化率，不等于机器人真实控制时间中的速度。 |

## 5. 源码定位

- [主模型](D:/work/embodied-intelligence/vla_brain/models/pi0/model.py)：按 `prefix → suffix → forward → loss → sample_actions` 回忆。
- [双专家与缓存](D:/work/embodied-intelligence/vla_brain/models/pi0/action_expert.py)：`JointExpertTransformer.forward / prefill / decode`。
- [块掩码](D:/work/embodied-intelligence/vla_brain/models/attention.py)：`block_attention_mask`；[π0 论文](https://arxiv.org/abs/2410.24164)。

注意：`from_config` 是随机初始化；`from_pretrained_vlm` 加载 VLM，不代表动作专家已经训练好。
