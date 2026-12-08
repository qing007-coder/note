# Offline RL：CQL(H) 从哪里解决 OOD 高估？

这篇对应 `embodied-intelligence/reinforcement_learning/cql` 的 Pendulum 教学实现。建议先看 [SAC](SAC.md) 的单步 Soft TD、Actor Loss 和双 Q。**CQL（Conservative Q-Learning）的核心是在固定数据上增加一项保守的 Critic Loss，阻止策略过分相信数据之外的动作价值。**

## 1. 离线 RL 为什么会有 OOD 问题？

### 为什么需要保守估值？

| | 在线 RL（PPO / TD3 / SAC） | 离线 RL |
| --- | --- | --- |
| 训练数据 | 可以边交互边收集，高估了某个动作，还能实际尝试并得到反馈 | 训练阶段只有一份固定数据集 |
| 动作估值出现错误 | 后续交互有机会提供纠正它的真实奖励和转移 | 只能依靠现有数据，无法主动补采验证 |

**OOD（Out-of-Distribution）动作**指在给定状态 s 下，数据集没有覆盖或很少覆盖的动作。它是逐状态判断的。例如向右施加 1.5 的力矩，在小车处于某个状态时可能很常见，在另一个状态时可能从未做过。连续动作下精确的浮点值几乎不会重复，因此实际判断的是附近状态下的动作分布有没有足够的数据支撑。

![Pendulum 的动作覆盖示意。相同的 +1.5 力矩在状态一缺少真实样本，在状态二处于数据覆盖范围。](formulas/cql-ood-actions.svg)

图是为理解概念画的示意，绿区代表局部的数据支撑范围。状态一的 +1.5 缺少对应的真实 reward 和 next_state，Q 网络只能通过其他样本外推。状态二的同一个力矩则有附近的数据样本。

假设 Q 网络把一个没数据支撑的动作估成 10，而几个有数据的好动作只有 3。离散 Q-learning 的 Bellman max 容易选中虚高的 10。SAC、TD3 通过 Actor 选出高 Q 动作，再用它的 Q 做 TD 目标，同样可能追到外推错误的动作。高估的值被写进上一状态的目标，反复 bootstrap 后就可能污染更多 Q。在线训练还能试试这个动作，离线训练无法获得新的反馈。

![持续同方向误差的几何级数累积。](formulas/cql-error-propagation.svg)

如果每次备份都引入同方向、大小约为 1 的系统性误差，折扣 γ = 0.99 时，长期累积最多可达到约 100 的量级。这解释了小的持续偏差为什么值得担心。单次误差经过反复折扣会衰减，100 倍是持续误差累积的示意，实际训练并非必然放大这么多。

### 代码怎么对应？

`cql/agent.py` 中普通的 Bellman MSE 只用 batch 的真实动作算 `data_q`。没有对应转移的候选动作没有直接的真实 TD 监督。接下来 CQL 会给这些候选动作额外设计一项损失。

**易错点。** 全局动作合法只说明它在 −2 到 2 之间。合法动作在某个状态下仍然可能属于 OOD。

## 2. 固定数据集是怎么造的？

### 为什么要有不同质量的经验？

Pendulum 的观测有三维（cosθ、sinθ、角速度），动作是一维力矩 torque，范围 −2 到 2。奖励通常为负，越接近 0 越好。这个环境每 200 步达到时间限制（`truncated=True`），自身没有自然终止（`terminated` 始终为 False）。

全用随机策略，数据可能很少包含成功摆起和保持直立的轨迹，算法难以凭空学出这些行为。全用高质量专家数据也能训练，甚至容易模仿，但动作覆盖可能很窄，OOD 问题依然存在，且不太容易展示如何从混合质量的数据里挑出好动作。教学代码将带噪声的手写控制器和纯随机策略混合，兼顾较好的经验、较差的经验和状态覆盖。这和 D4RL 的 medium-expert / medium-replay 等混合质量或广泛回放的数据设置有相似动机，具体的混合配方不同。

### `offline_pendulum.py / collect_dataset()`

每个回合开始时抽一次分支，整个回合保持该分支。60% 概率使用手写引导控制器，40% 概率均匀随机推。

```python
guided = rng.random() < 0.6            # 回合级决定用哪一种采集策略

if guided:
    angle = np.arctan2(sin_theta, cos_theta)  # 从三维观测恢复角度
    if abs(angle) < 0.65 and abs(velocity) < 2.0:
        torque = -6 * angle - 1.5 * velocity  # 接近直立且速度较小，PD 纠偏
    else:
        energy_error = 15 * (1 - cos_theta) - 0.5 * velocity**2  # 相对于直立的能量差
        torque = 2 * np.tanh(0.3 * energy_error * velocity)  # 用能量误差控制摆起
    torque += rng.normal(0, 0.25)      # 引导动作加噪，扩大局部覆盖
else:
    torque = rng.uniform(-2, 2)         # 随机回合均匀采样力矩
action = np.array([np.clip(torque, -2, 2)], dtype=np.float32)  # 限幅
```

这里“专家”是手写启发式控制器。靠近直立时，位置误差和速度误差给出反向力矩。远离直立时按能量控制尝试摆起。它没有经 RL 训练，动作也不保证每一步都最优。

```python
next_state, reward, terminated, truncated, _ = env.step(action)  # 数据生成阶段允许交互
dataset.append(Transition(state, action, reward, next_state, terminated))  # 保存真实转移
state = next_state                    # 下一次从这一步实际到达的状态出发
if terminated or truncated:
    state, _ = env.reset()            # 回合结束，准备新回合
    guided = rng.random() < 0.6       # 新回合重新选择采集策略
return tuple(dataset)                 # 采集完成后返回固定序列
```

每条 Transition 是五元组（s, a, r, s′, terminated）。超时截断只是环境重置边界，对这个单步 TD 示例仍应保留截断时下一状态的 bootstrap，所以只把自然终止标记存入记录。tuple 保证外层序列不可增删，内部的 NumPy 数组仍可能被修改，训练代码并不修改它们。

### `train_offline()` 训练与评估

```python
dataset = collect_dataset(env, args.data_steps, args.seed)  # 默认先收集 20,000 条
print(f"{name} dataset={len(dataset)} initial_eval={evaluate(env, agent.action, 5, args.seed + 10_000):.2f}", flush=True)  # 初始评估
for update in range(1, args.updates + 1):                 # 默认 8,000 次更新
    metrics = agent.learn(transition_batch(rng.sample(dataset, 128)))  # 固定数据无放回抽 batch
print(f"{name} eval_return={evaluate(env, agent.action, 5, args.seed + 10_000):.2f}")  # 同种子最终评估
```

训练循环内部没有 `env.step()`。只有数据生成和训练前后的评估使用环境，评估种子为 `seed + 10_000` 起的五个连续种子，保证初始条件可比。

**易错点。** 训练期间可以在网络内部生成动作并求 Q。禁止的是通过环境交互给这些动作获取新的真实 reward，固定数据集不会因此增加。

## 3. CQL 相对 SAC 改了哪一步？

### 为什么改 Critic 就能影响 Actor？

SAC 的 Actor 优化 Q 和熵。只要 Critic 把 OOD 估得很高，Actor 就有动力去那个没有数据的区域。CQL 保留这种策略优化方式，让 Critic 学得保守一点。Actor 仍追求高 Q，却更容易被引向数据支撑充分的动作。

| 更新环节 | 这个 CQL(H) 教学实现 |
| --- | --- |
| 1. 采 Batch | 仍然均匀抽经验，但来源变为固定数据集 |
| 2. Bellman Target | 仍用 SAC 的 Soft TD：当前 Actor 采下一动作，双目标 Q 取最小值再加熵项 |
| 3. 更新 Critic | **核心算法改动。原来的 MSE 加 CQL 保守项** |
| 4. 更新 Actor | 沿用 SAC 的熵与双 Q 目标 |
| 5. 软更新 Target | 沿用 Polyak averaging，每次混入在线 Q 参数的 0.5% |

![双 Q 的 SAC 软目标、加入保守项的 Critic Loss，以及 SAC Actor Loss。](formulas/cql-soft-target.svg)

s、a、r、s′、d 是真实数据转移，d 为自然终止标记。a′ 和带波浪线的动作分别是当前 Actor 在下一状态、当前状态新采样的动作。πθ 是策略，φ_j 和带横线的 φ_j 分别表示第 j 张在线、目标 Q 参数，γ = 0.99。y 是单步 TD 目标，D 表示固定数据集，E 表示取平均，C(Q) 是稍后展开的保守差值。α_ent 是熵权重，α_CQL 是保守强度，它们是两个不同参数。

用人话说，两个 Critic 仍要预测实际数据的长期软回报，但还要额外为那些「候选 Q 相对数据 Q 太高」的情况付出 Loss。Actor 依旧采动作、取双 Q 的较小值、奖励高分并兼顾熵。

### `cql/agent.py / __init__()` 和更新关键行

```python
self.entropy_weight = 0.2          # 固定 SAC 熵系数
self.conservative_weight = 1.0     # α_CQL，保守惩罚的力度
self.num_proposals = 5              # K，每种候选分布在每个状态抽多少动作

# 双目标 Q 和下一动作的 log_prob 先在 no_grad 中算好
target = rewards + 0.99 * next_q.masked_fill(terminated, 0.0)  # 标准 Soft TD
# 对每张在线 Critic：
critic_loss += F.mse_loss(data_q, target) + self.conservative_weight * gap  # 两种损失一起反传
# 更新 Actor 时：
actor_loss = (self.entropy_weight * log_prob - q).mean()      # SAC 的 Actor Loss
soft_update(self.q1, self.target_q1)                         # 在线 Q1 → 目标 Q1
soft_update(self.q2, self.target_q2)                         # 在线 Q2 → 目标 Q2
```

这里的核心算法增量只在 Critic Loss。相比之前的 SAC 源码，还有固定数据采样和固定熵系数的教学简化。之前的 SAC 会自动调 α_ent，本实现直接设为 0.2，Actor 仍冻结双 Q 的参数、保留 Q 对动作的梯度。

**易错点。** Actor 这里仍能采到 OOD 动作，CQL 给的是通过 Q 估值形成的软约束。它没有硬性把动作裁到数据支撑范围，也不会用行为克隆直接限制 Actor。

## 4. 为什么 Loss 里要现场造两类候选动作？

### 两类数据分别有什么用？

| 变量 | 动作来源 | 有没有真实转移 | 参与哪项 Loss |
| --- | --- | --- | --- |
| `data_q` | batch 里的实际动作 | 有 reward 和 next_state | Bellman MSE 和保守 gap |
| `random_q` | 在动作上下界之间均匀采 | 没有新转移 | 保守 gap |
| `policy_q` | 用当前 Actor 在 batch 状态上采 | 没有新转移 | 保守 gap |

两个候选分布各有作用。均匀动作扫到 Actor 还没尝试的区域，当前策略动作专门检查 Actor 此刻想做的事情。候选里可能有 OOD 动作，也可能恰好落在有数据支撑的区域。算法无需事先知道谁是 OOD。

### `learn()` 怎么实现 repeat 和采样？

```python
batch_size, obs_dim = states.shape  # 读取 B 和状态维度
count = self.num_proposals         # 每个分布的候选数量 K
repeated = states[:, None].expand(-1, count, -1).reshape(-1, obs_dim)  # 每个状态配 K 个动作
```

假设 B = 128、K = 5、观测维度 = 3，逐步展开：

| 操作 | 张量形状 | 含义 |
| --- | --- | --- |
| `states` | [128, 3] | 原始 batch 状态 |
| `states[:, None]` | [128, 1, 3] | 中间插入候选动作维 |
| `.expand(-1, count, -1)` | [128, 5, 3] | 把每个状态逻辑复制 5 份 |
| `.reshape(-1, obs_dim)` | [640, 3] | 展平后一次前向配 640 个候选动作 |

展平顺序是 s₁ 重复 K 次、接着 s₂ 重复 K 次，和后面按 [B, K] 还原 Q 值的顺序对应。

```python
with torch.no_grad():
    policy_actions, policy_log_prob = self.actor.sample(repeated)  # [B*K, 1] 与 [B*K]
    random_actions = self.low + (self.high - self.low) * torch.rand_like(policy_actions)
    # 上一行每维均匀采样到环境动作范围
    uniform_log_prob = -(self.high - self.low).log().sum()          # 均匀分布的 log 密度
    densities = torch.cat((
        uniform_log_prob.expand(batch_size, count),                # [B,K] 均匀候选的 log 密度
        policy_log_prob.reshape(batch_size, count)                  # [B,K] 策略候选的 log 密度
    ), dim=1)                                                      # [B,2K]
```

Pendulum 的动作区间长度为 4，均匀密度是 1/4，对数密度是 −log(4)，约 −1.386。连续动作这里用的是修正 Tanh 和缩放后的**概率密度**。需要用候选分布的密度，是因为 CQL 想估计整个动作空间上的积分。采样分布若偏向某些区域，必须通过重要性采样把它校正回来。

```python
data_q = critic(states, actions)                                  # [B] 实际动作的 Q
random_q = critic(repeated, random_actions).reshape(batch_size, count)  # [B,K]
policy_q = critic(repeated, policy_actions).reshape(batch_size, count)  # [B,K]
gap = conservative_gap(torch.cat((random_q, policy_q), dim=1), densities, data_q)
# 将 [B,2K] 候选 Q 与相同顺序的 log 密度送进 gap
```

候选动作和密度采样时不计算 Actor 梯度。候选动作送进 Critic 后正常计算 Q 和梯度，保守项只会训练 Critic。

**易错点。** Loss 中不只有真实记录。CQL 的关键就是把现场产生、没有新真实 reward 的候选动作也放进保守 Loss，专门约束 Bellman MSE 覆盖不到的外推动作。

## 5. 核心：conservative_gap 到底在压谁？

### 为什么要一边压候选，一边抬真实数据？

![CQL(H) 保守项：全动作的 log 积分减去数据动作的平均 Q。](formulas/cql-conservative-gap.svg)

图中 D 是固定数据集，A（积分下标中的花体 A）是合法动作空间，πβ 是数据的行为策略或经验条件动作分布。保守强度 α_CQL 由总 Loss 在 gap 外面乘上。

- **A 项（log 积分）**在梯度下降时给高估值的候选动作更大的向下压力。
- **B 项（数据 Q，前面带减号）**在梯度下降时给数据动作向上的压力。再配合真实数据的 TD MSE，让正常 Q 尽量靠近回报目标。
- 两项相减是在学习**相对高低关系**。如果把同一状态所有动作的 Q 都平移相同常数，gap 会保持不变。所以保守项的核心是让数据动作相对于候选动作更有吸引力。

### 代码为什么是 logsumexp 减 log 密度？

连续动作有无数个，不能枚举积分。用抽样近似这个积分，再取 log。

![重要性采样展开：先按候选各自密度校正，再将 2K 项取算术均值、取 log、减去数据动作 Q。](formulas/cql-gap-estimate.svg)

p 是任意覆盖积分区域的候选密度，p_i 是第 i 个候选所属分布的密度，z_i 是 Q 减去该候选对数密度后的值，a_data 是实际记录的动作。每个状态用了 K 个均匀候选和 K 个策略候选，总数为 2K。各自校正后，先对积分本身估计再取 log。有限采样下 log 估计仍可能有偏差。

```python
log_integral = torch.logsumexp(q_values - log_densities, dim=1) - math.log(q_values.shape[1])
# q_values - log_densities：在 log 空间完成 exp(Q) / proposal_density
# logsumexp(dim=1)：聚合每个状态的 2K 个候选
# -log(2K)：把 2K 项的和变成平均值，避免候选越多值自然越大
return (log_integral - data_q).mean()  # 先逐状态减掉真实动作 Q，再对 batch 平均
```

**这里 logsumexp 可以理解成平滑的 max。** 它先取指数再聚合，特别大的 z 会贡献绝大部分指数和。同时它仍然能对每个输入给出连续的梯度。普通 max 在唯一最大项处也可导，但只有最大项收到梯度，并列最大处不可微。logsumexp 让近似并列的候选也收到有区别的梯度。

### 梯度到底分给谁？

![候选 Q 的梯度是校正分数的 softmax，独立的数据 Q 项系数为 −1。](formulas/cql-gap-gradient.svg)

把候选和数据 Q 的输出先视作独立变量，并固定候选密度。第一项的梯度就是 softmax 权重，总和为 1。梯度下降会压低候选 Q，谁的校正分数 z 更大，就重点压谁。对 data_q 的直接梯度是 −1，所以更新方向是把 data_q 拉高。实际还要乘 α_CQL、除以 batch 大小，然后沿共享网络参数反传。

假设候选密度都相等，Q 的排序也就是 z 的排序：

| 候选 Q | 各自分到的梯度 | 直觉 |
| --- | --- | --- |
| [1.0, 1.1, 0.9] | 33.22%、36.72%、30.06% | 三个值差不多，压力接近均匀 |
| [0.0, 0.0, 10.0] | 0.00454%、0.00454%、99.9909% | 近乎所有压力都集中在虚高离群点 |

真实情况下密度不同，压力看的是 Q 减 log 密度后的分数。CQL 用密度校正来避免单纯因为采到了高概率区域就把它算成全空间的代表。

### Pendulum 手算一轮

固定某个状态，假设四个候选 Q 分别是 `[1.0, 1.5, 8.0, 0.5]`，其中 8.0 来自 OOD 动作。真实数据动作的 Q 是 3.0。为直观演示，暂时假定候选密度相等，把四个候选和数据 Q 看成独立可调的数，α_CQL = 1，只看 gap 的更新效果。若 TD 目标此时恰好也是 3，Bellman MSE 在初始点的梯度为 0。

| Q 输出 | 更新前 | gap 梯度 | 演示用步长 3 更新后 |
| --- | ---: | ---: | ---: |
| 候选动作 1 | 1.0 | +0.00091 | 1.00 |
| 候选动作 2 | 1.5 | +0.00150 | 1.50 |
| 候选动作 3（OOD） | 8.0 | +0.99704 | 5.01 |
| 候选动作 4 | 0.5 | +0.00055 | 0.50 |
| 数据动作 | 3.0 | −1.0 | 6.0 |

更新前如果在这组动作内取最大值，会选 OOD 的 8。更新后数据动作的 6 高于 OOD 的 5.01，最大值就改选数据动作。这里演示的是独立输出变量的一次梯度下降，步长选 3 是为了直观看到换位。真实实现是共享 Q 网络、Adam 步长 0.0003，还有持续存在的 TD MSE，不能把表里的更新后数值当作源码实测。SAC 实际也由 Actor 在连续空间内寻找高 Q 区域。

**易错点。** 候选动作若正好是数据内动作，也会收到向下的梯度。它还会从 data_q 和监督项得到反馈，三者在共享参数上叠加。保守项会改变相对估值，没有保证任意一次更新都让数据动作成为最大 Q。

## 6. CQL 的“掰正”到底是什么？怎么调？

### 它不知道 OOD 的正确 Q

CQL 无法凭空知道数据外动作的真实奖励和后续价值。**它做的是保守压制，目的是减轻危险的高估，而准确数值仍由可获得的监督决定。** 有些 OOD 可能本来是好动作，候选也可能是在数据内的好动作。给未知动作施压会牺牲一部分潜在收益，这是离线条件下的取舍。

### 代码的两个新参数

| 参数 | 调大以后 | 调小以后 |
| --- | --- | --- |
| `conservative_weight`（α_CQL） | 更重视候选 Q 相对于 data_q 的排序，高估通常更受约束，可能过分保守 | 更重视拟合 TD MSE，可能让外推偏差主导 Actor |
| `num_proposals`（K） | 每状态候选更多，通常能更好覆盖动作区域和估计积分，但 Q 前向开销增加 | 计算更快，容易漏掉某个尖峰，积分估计波动可能更大 |

α_CQL = 0 时，保守项不再影响优化，退化为固定数据上的 SAC。数据覆盖越差，价值高估和策略跑偏的风险越大。即便 α = 0，当前代码仍会计算 gap 用于日志。

**建议做三组对照实验**。改 `cql/agent.py` 的 `self.conservative_weight` 为 0、1、10，其余默认设置和种子相同。在 `reinforcement_learning` 目录下分别运行 `python -m cql.train --seed 42`。训练日志会每 2000 次更新打印 critic_loss 和两张 Q 的平均 conservative_gap。

| α_CQL | 预期观察（需实测） |
| --- | --- |
| 0 | gap 未受保守项控制，可能较高或随训练扩大，eval_return 容易因 OOD 高估而表现差 |
| 1 | 源码默认值。有机会压住虚高 Q，同时让真实 TD 回归发挥作用 |
| 10 | gap 可能压得更低，但可能导致策略偏保守，eval_return 未必比 α=1 更好 |

**易错点。** Pendulum 的 eval_return 越接近 0 越好。结合初始和最终 eval_return、gap 随训练的变化判断，而 gap 越低也不能直接推出策略越好。以上三组是建议实验，尚未运行。

## 7. 下一个算法：IQL 与 CQL 的不同思路

IQL 用 expectile regression 在数据集内部隐式偏向高价值动作，让 V(s) 接替连续动作上的 max 查询，Q 的更新目标变成“即时奖励 + 折扣后的下一状态 V”，然后用优势加权行为克隆提取策略，从而避开对数据外候选动作的 Q 查询。它无需 CQL 用的 proposal、密度校正和平衡 gap 的 α_CQL。

| | CQL | IQL |
| --- | --- | --- |
| OOD 怎么处理 | 主动造候选，利用 gap 压高 Q 的风险 | 训练价值时只查询数据动作的 Q，通过 V 做隐式选择 |
| 更新策略 | SAC Actor 追求保守 Q 和熵 | 提高高优势数据动作的模仿权重 |

**易错点。** IQL 学到的实际策略仍可能生成数据外动作。它的关键保障是训练价值与策略时无需主动查询这些动作的 Q。仓库的 IQL 还把奖励乘 0.1 控制数值尺度，原理仍是一步价值 bootstrap。

**最后复习一句话**：CQL 在离线 SAC 的 Critic MSE 上加保守项，把实际动作的相对 Q 抬高、把最可疑的虚高候选压下去，让追求高 Q 的 Actor 尽量在固定数据支撑的范围里改进。
