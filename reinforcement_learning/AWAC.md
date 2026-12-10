# AWAC 复习笔记

AWAC（Advantage-Weighted Actor-Critic）是 **off-policy Actor-Critic**。普通行为克隆给每条记录相同的模仿权重。AWAC 用 Critic 判断记录里的动作比当前策略在同一状态下的平均表现好多少，再给高优势动作更大的权重。同一套更新既能用历史数据预训练，也能在获得在线交互权限后继续学习。

## 1. Replay Buffer 怎么串起离线和在线？

`awac/train.py` 先把历史转移写进经验池，离线阶段只从池里抽样更新。在线阶段用当前高斯 Actor 采样动作与环境交互，把新转移加进**同一个池**，再从整个池均匀抽样。这样，策略变化后还能继续利用较早的经验。默认收集 10,000 条历史数据，离线更新 4,000 次，再在线交互 10,000 步，每批抽 128 条。混合比例随经验池构成变化。独立评估环境用变换后的策略均值选动作，以原始奖励计分。

每条记录是 `(s, a, r, s′, terminated)`。B 表示 batch 大小，Pendulum 的 `obs_dim = 3`、`action_dim = 1`。

| 模块 | 输入 → 输出 | 作用 |
| --- | --- | --- |
| 双 Critic | `[B, obs_dim]` 和 `[B, action_dim]` → 各自的 Q `[B]` | 给指定动作估长期回报 |
| 两张目标 Q | 同样的输入 → 两份较慢变化的 Q `[B]` | 给 TD 更新提供相对稳定的目标 |
| Actor | `[B, obs_dim]` → 高斯均值、log 标准差，各为 `[B, action_dim]` | 经 tanh 和缩放后采样动作，也能给回放动作算 log 密度 |

## 2. Critic 用双 Q 学普通折扣回报

单张 Q 可能把某个动作偶然估高，这个高值又会随着 TD 目标传回更早的状态。两张目标 Q 对**同一个下一动作**取较小值，可减轻单个网络虚高的影响。目标网络从在线网络软更新，减慢监督目标的变化。两张 Q 都估偏时，取小值仍可能有误差。

![AWAC 的单步 TD 目标、双 Q 均方误差和目标 Q 软更新。](formulas/awac-critic.svg)

当前 Actor 在下一状态 s′ 采一个动作 a′，两张目标 Q 给它打分。折扣后的较小值加上本步训练奖励 r，就是固定目标 y。d 是自然终止标记，终止后只剩本步奖励。D 表示回放数据，图中两个在线 Q 参数记作 φ₁、φ₂，带横线的是目标参数。两张在线 Q 都用回放中的实际动作 a 拟合同一个 y，目标参数按 τ 慢慢向在线参数靠拢。

```python
# awac/agent.py / _learn_critics()
with torch.no_grad():
    next_actions, _ = self.actor.sample(next_states)  # [B, action_dim]
    next_q = torch.minimum(
        self.target_q1(next_states, next_actions),
        self.target_q2(next_states, next_actions),
    )  # [B]，逐样本取较小的目标 Q
    target = self.reward_scale * rewards + self.gamma * next_q.masked_fill(terminated, 0.0)
loss = F.mse_loss(self.q1(states, actions), target) + F.mse_loss(self.q2(states, actions), target)
```

源码将奖励乘 0.1，取 γ = 0.99。自然终止清零后续价值，时间上限截断只触发环境重置，仍用重置前保存的下一观测做 bootstrap。TD 目标沿用 SAC 风格的双 Q 结构，回归的是普通折扣回报，**没有 SAC 的熵项**。目标计算停梯度，最后用 `continuous.py / soft_update()` 把在线参数按默认 τ = 0.005 混进目标 Q。

## 3. 核心之一：用 K 次采样估计当前策略的平均表现

一个数据动作的 Q 为 10，看起来很高，但当前策略在这个状态平均能拿多少？AWAC 给当前 Actor 的多个采样动作打分，用均值作基线。这样就能比较**这一条数据动作**和**当前策略在同一状态下的平均动作**。

![当前策略的状态价值是动作价值的期望。实现取 K 个策略动作的双 Q 小值做平均，再用数据动作的双 Q 小值减去该平均值。](formulas/awac-advantage.svg)

图中 π 是当前策略。理论上的 V^π 是按 π 抽动作后，其真实动作价值 Q^π 的期望。源码用双在线 Q 的较小值作估计，给每个状态独立采 K 次。带帽符号表示估计量，k 是候选编号，带波浪线的 aₖ 是当前策略采出的第 k 个动作。

```python
# awac/agent.py / _advantage()，整个方法用 @torch.no_grad()
data_q = torch.minimum(self.q1(states, actions), self.q2(states, actions))  # [B]，回放动作
repeated = states.repeat_interleave(K, dim=0)            # [B*K, obs_dim]，相同状态的 K 行相邻
sampled_actions, _ = self.actor.sample(repeated)         # [B*K, action_dim]，每行独立采样
sampled_q = torch.minimum(
    self.q1(repeated, sampled_actions), self.q2(repeated, sampled_actions)
)                                                       # [B*K]
baseline = sampled_q.reshape(B, K).mean(dim=1)           # [B, K] → [B]，逐状态求均值
advantage = data_q - baseline                           # [B]
```

例如 B 为 2、K 为 4，重复后前四行都是第一个状态，后四行都是第二个状态。Actor 给每一行重新抽噪声，随后 `reshape(B, K)` 把同一状态的四个 Q 放回一行。源码 K = 4。增加 K 通常能减少蒙特卡洛采样方差，但开销随 B×K 增长，Critic 自身的估值偏差仍会保留。

假设数据里的动作 A 得分 10，Actor 在同一状态下抽出的四个动作分别得 6、8、7、9。

![基线是 7.5，数据动作得 10，所以估计优势是 2.5。](formulas/awac-advantage-example.svg)

数据动作比策略的平均表现好 2.5，值得提高模仿权重。**这段代码计算的是 Advantage。KL 散度比较的是两个动作分布，采样 Q 求均值的这一步没有计算 KL。**

## 4. 用指数权重做加权行为克隆

![权重由优势除温度后取指数。源码先裁剪指数输入，再用固定权重乘回放动作的 log 密度。](formulas/awac-weighted-bc.svg)

λ 是模仿温度，`w_max` 是权重上限，θ 是 Actor 参数。优势为正时提高模仿权重，等于零时权重为 1，为负时权重小于 1。只看未触发上限的样本，λ 越小，优势差异放大得越明显。λ 越大，各条记录越接近等权模仿。源码先在 log 空间裁剪，再做指数运算，既限制极端样本对批次梯度的影响，也避免指数上溢。Pendulum 示例用 λ = 0.3、权重上限 20。奖励缩放会改变优势的量级，读这两个设置时要一起考虑。

下面用 λ = 2 演示，表里的权重均未触发上限。

| Advantage | 4 | 2 | 0 | −2 | −4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 权重 | 7.39 | 2.72 | 1 | 0.37 | 0.14 |

```python
# awac/agent.py / learn()，Advantage 已在 no_grad 下算好
weights = (
    advantage / self.temperature
).clamp(max=math.log(self.max_weight)).exp()  # [B]
log_prob = self.actor.log_prob(states, actions)  # [B]，为回放中的实际动作算 log 密度
actor_loss = -(weights * log_prob).mean()      # 标量，只更新 Actor
```

| 动作 | 用途 |
| --- | --- |
| 当前 Actor 在 s 采样的 K 个动作 | 估当前策略的平均 Q，给数据动作提供比较基准 |
| 回放中在 s 实际执行的动作 | 算 `data_q` 和 `log_prob`，供加权最大似然更新 |
| 当前 Actor 在 s′ 采样的动作 | 只用于 Critic 的 TD 目标 |

最小化负 log 密度，会推动 Actor 给已记录的动作分配更高密度，优势权重决定每条记录的贡献。直接最大化 Q 会让策略沿 Q 的梯度寻找高分动作，离线阶段更容易追到数据缺少支撑的虚高区域。AWAC 把策略梯度放在**拟合实际动作**上，采样动作的 Q 只作为数值信号。**Critic 的 TD 目标和优势基线仍会查询当前策略采样的动作**，因此估值误差和数据覆盖仍然重要。

连续动作的 `log_prob` 是对数密度。这里复用 `iql/network.py / DatasetPolicy.log_prob()`，先将回放动作逆缩放到 tanh 范围，裁到 ±0.999 后用 `atanh` 还原到高斯空间，再修正 tanh 与动作缩放的 Jacobian。即使 Actor 是随机高斯策略，这个加权似然也只评价**回放记录里的动作**。SAC 的显式熵奖励则来自当前策略分布，进入 Actor 和 Soft TD 目标。**AWAC 没有这一项。**

## 5. KL 为什么能解释指数加权？

KL 散度用 P 自己的采样分布，平均比较 P 和 Q 给同一结果的密度比。交换顺序一般得不到相同值。这里公式首行的 P、Q 是概率分布。后面 π 是待改进的策略，πβ 是收集数据的行为策略或经验分布，ε 是允许偏离的预算。

![在与行为策略的 KL 距离受限时最大化期望优势，拉格朗日解将行为分布按指数优势重加权。](formulas/awac-kl.svg)

固定状态后，理论上想把更多概率给高优势动作，同时让新策略和行为策略保持接近。把 KL 约束写成拉格朗日惩罚，乘子 λ 决定偏离行为策略的代价。对每个动作的概率求解，得到「原行为概率 × 指数优势权重」，再用 Z(s) 归一化。高优势动作在行为分布已有的质量上获得更多份额。

工程上只要从回放抽到行为动作，再用指数权重做最大似然，就能近似拟合这份重加权分布。这个实现用了估计优势、权重上限，且未按状态除以 Z(s)。这些都属于工程近似，训练中**不显式计算 KL Loss，也不保证满足某个指定的 ε**。KL 解释的是权重形式的来源，上一节的平均 Q 基线负责估优势。

## 6. 和 PPO、SAC、CQL、IQL 放在一起记

| 维度 | PPO | SAC | CQL | IQL | AWAC |
| --- | --- | --- | --- | --- | --- |
| 数据 | 新鲜 rollout，on-policy | 回放，off-policy | 固定离线数据 | 固定离线数据 | off-policy 回放，可离线预训练后在线微调 |
| Critic | V | 双 Q | SAC 风格双 Q 加保守惩罚 | Q 加 Expectile V | 双 Q |
| Actor 更新 | 裁剪后的策略梯度 | Q 与显式熵 | SAC 风格策略优化 | 优势加权 BC | 优势加权 BC |
| Advantage 来源 | GAE | 非核心 | 非核心 | 数据 Q 减 Expectile V | 数据 Q 减当前策略动作的平均 Q |
| 主要设计 | 让过大的有利方向变化停止增加代理目标收益 | 兼顾回报与熵 | 下压可疑的高 Q 候选 | 在价值训练中绕开 OOD 动作查询 | 多模仿比当前策略表现更好的记录 |

**IQL 与 AWAC 的 Actor 都按指数优势加权模仿数据动作。** IQL 学一张偏向高价值数据动作的 V 网络，Q 用下一状态 V 做目标。AWAC 直接从当前 Actor 抽动作，用平均 Q 得到策略基线，Critic 仍查询下一状态采样动作的目标 Q。[PPO](PPO.md) · [SAC](SAC.md) · [CQL](CQL.md) · [IQL](IQL.md)

## 7. 一次更新的数据流

![从 Replay Buffer 抽样。先更新双 Critic，再用当前 Actor 采 K 个动作估计 V，计算数据动作优势并转为指数权重。以加权行为克隆更新 Actor，最后软更新两张目标 Q。](formulas/awac-training-flow.svg)

`AWACAgent.learn()` 先做 Critic 优化，优势使用**刚更新的双在线 Q**。Actor 优化完后才同步两张目标 Q。在线阶段只给流程起点增加新经验，后面的梯度更新顺序与离线阶段相同。

## 8. 复习提纲

- **估值与比较**。双 Q 取小值缓解高估，用当前策略的采样均值估 V，再用优势判断记录中的动作好多少。
- **加权与模仿**。KL 约束导出指数加权的形式，权重决定每条数据动作对加权 BC 的贡献。
- **离线到在线**。先用历史数据学，再把在线采到的转移追加到同一个 Replay Buffer，继续用同一套损失更新。

## 面试重点

- **为什么普通 BC 不够？** 等权拟合会一起模仿好动作和差动作。AWAC 给相对当前策略更好的数据动作更大权重。
- **为什么不直接最大化 Q？** 沿 Q 搜动作可能追到离线数据支撑不足的虚高估值。加权似然将策略更新落在已执行动作上。
- **为什么没有显式 KL Loss？** KL 约束从理论上导出指数重加权，代码用回放样本上的加权最大似然近似拟合。
- **有 `log_prob` 就有 SAC 那样的熵正则吗？** AWAC 对回放动作算 log 密度，用来拟合这些动作。SAC 对自身分布加入熵目标。
- **和 IQL 最容易记混的地方？** IQL 学 Expectile V 并用于 TD。AWAC 采样估当前策略的平均 Q 作为优势基线，TD 仍要给下一动作查目标 Q。
