# IQL 复习笔记：从固定数据里挑好动作

结合 `embodied-intelligence/reinforcement_learning/iql` 的 Pendulum 教学实现。**Implicit Q-Learning 的“隐式”在于**，用 V 从数据动作的 Q 值里估计一个偏向高值的基准，再用这个 V 做 TD 更新。整个训练过程可以避开对新生成动作的 Q 查询。

## 1. 三个网络各管什么？

训练只从固定数据集抽取真实转移 `(s, a, r, s′, terminated)`。Pendulum 中，`s` 是 3 维观测，`a` 是 1 维力矩。以下 B 表示 batch 大小，源码每次抽 128 条。

| 网络 | 输入 → 输出 | 本轮靠什么学 |
| --- | --- | --- |
| Q Network | 状态 `[B, 3]` 和动作 `[B, 1]` 拼成 `[B, 4]` → 指定动作的 Q `[B]` | 用奖励和下一状态的 V 构造目标，回归**数据动作**的 Q |
| Value Network | 状态 `[B, 3]` → 状态价值 `[B]` | 用 Expectile Regression 拟合数据动作的 Q，让较高的 Q 对基准影响更大 |
| Actor Network | 状态 `[B, 3]` → 高斯的均值和 log 标准差，各为 `[B, 1]` | 根据 Q 和 V 的差，为每条**真实记录的动作**分配模仿权重 |

**V 看 Q，Q 看 V，Actor 两边都看。** Q 和 V 交替更新，跨步骤传递更新后的数值。每个 Loss 把提供监督信号的另一边当成常数，只更新自己负责的网络。Actor 使用的是高斯策略，但本实现训练 Actor 时直接给数据动作算 log 密度。评估才用策略均值经 tanh 和缩放得到环境动作。

## 2. Expectile Regression：为什么 V 要偏向高分？

普通 MSE 会把同一状态的数据动作 Q 拟合到均值。数据里混着好动作和差动作时，均值容易被差动作拉低。IQL 希望 V 在 TD 目标里代表**数据支持范围内偏好的后续表现**，也希望它能充当 Actor 挑选较好动作的基准，于是让高于 V 的 Q 在回归里说话更有分量。

![Expectile Value Loss。残差等于数据动作 Q 减去状态 V。正残差的平方乘 τ，负残差的平方乘 1−τ，再对数据集取平均。](formulas/iql-expectile.svg)

图中 `Q_data` 是数据动作的参考 Q，源码用两个目标 Q 的较小值。`u` 是残差，τ 控制正负误差的权重，E_D 表示对数据采样取平均。源码用 `u > 0` 判断正分支，图中写成 `u ≥ 0`。在 0 处残差和梯度都是 0，两种写法的优化结果相同。

- **Q > V**：V 估低了，提高 V 会缩小误差。τ = 0.7 时，这一侧用 0.7 加权，向上推得更强。
- **Q < V**：V 估高了，降低 V 会缩小误差。这一侧只用 0.3 加权，同样大小的误差往下拉得更弱。

### 手算 Q = [2, 4, 6, 8, 10]

假设五个动作等权出现，V 是这个状态唯一可调的标量。

| τ | 在 V = 6 时发生了什么？ | 最终基准 |
| --- | --- | --- |
| 0.5 | 上面有 8、10，下面有 4、2。差值大小对称，拉力抵消 | **6**。等价于均值回归，Loss 只差一个常数倍 |
| 0.7 | 上方两项的加权差为 0.7 × (2 + 4) = 4.2，下方两项的加权差绝对值为 0.3 × (4 + 2) = 1.8 | V 继续上升，直到两边拉力平衡。这个例子的最优值约为 **7.04** |

到了 7.04 附近，上方只剩 8、10，下方有 2、4、6。每条数据按它**离 V 有多远**继续贡献拉力。所以 **τ = 0.7 的 expectile 也会受极端 Q 值的大小影响**，而第 70 百分位数主要看有多少样本排在前面。V 有一定贪心倾向，但仍是数据 Q 的加权折中。这个例子里最大值是 10，V 约为 7.04。

源码对应 `iql/agent.py` 的 `expectile_loss()`。它用 `torch.where` 选权重，再对加权平方误差取均值。实际连续状态很少完全重复，网络依靠共享参数从附近状态的样本泛化，手算例子用于理解单个状态上的优化方向。

## 3. Q 的 Bellman Backup：为什么直接读 V(s′)？

在之前的 SAC 里，下一状态 s′ 的 TD 目标要用当前策略采样 a′，再查询目标 Q。离线时，即便 s′ 来自数据，**配上新采样的 a′ 仍可能落到数据支撑范围之外**。Q 对这组输入只能外推。碰巧给了高分，虚高的值又会经 TD 目标传回前一状态。

IQL 用在数据动作上学到的 V(s′) 直接补上后续价值。更新当前 Q 时，只给数据中实际执行的 (s,a) 算分。这样保留一步 bootstrap，又避开了在下一状态搜索或采样动作再问 Q 的步骤。

![Q 使用即时训练奖励加折扣后的下一状态 V 作目标，并对 TD 目标做均方回归。Pendulum 示例中训练奖励乘 0.1。](formulas/iql-bellman.svg)

图中 s′ 是真实记录的下一观测，d 是自然终止标记，γ 是折扣，y 是训练目标。每张在线 Q 用真实数据动作的预测拟合同一个 y。这个实现对两张在线 Q 的 MSE **求和**。

- **Reward Scaling**：`r_train` 为原始奖励的 0.1 倍，控制 Q 和优势的数值范围。评估仍累加原始环境奖励。0.1 是本例的设置，奖励尺度改变后，Actor 权重对优势的敏感度也需要一起考虑。
- **Discount Factor**：γ = 0.99。本步真实奖励直接用，下一状态的估值打折后再加进来。
- **Terminated mask**：自然终止时清零 V(s′)，只留本步奖励。Pendulum 达到时间上限时，训练仍用该步实际取得、重置前的下一观测做 bootstrap。

**离线数据有真实 Reward。** 已记录的 (s,a,r,s′) 就是 TD 学习的材料。训练时无法对另外生成的动作调用环境获取新的真实 r 和 s′。V 避开了 OOD 动作查询，但如果数据对 s′ 附近的覆盖本来就很弱，V 也可能估偏。

## 4. Actor：为什么用优势加权模仿？

普通行为克隆给每条数据动作相同的模仿权重。固定数据混着手写控制器和随机动作时，等权模仿容易把差动作也学进去。IQL 根据动作比基准好多少来分配权重，然后提高策略对这些**已记录动作**的拟合程度。

![Actor 用数据 Q 减去 V 得到优势，将 β 倍优势取指数作为模仿权重，再最小化加权负对数似然。](formulas/iql-weighted-bc.svg)

图中 A 是优势，β 控制权重对优势差异的敏感度，w 是模仿权重，π_θ 是 Actor 的策略。连续动作的 `log π(a|s)` 是**该数据动作的对数密度**。计算权重时使用已停止梯度的优势，Actor 更新只走策略的 log 密度。

### 手算 A = [−2, 0, 2]，β = 1

| 数据动作的优势 | 指数权重 | Actor 怎么学 |
| --- | ---: | --- |
| −2 | exp(−2) ≈ **0.135** | 低于基准，少模仿 |
| 0 | exp(0) = **1** | 基准水平，保留普通权重 |
| 2 | exp(2) ≈ **7.389** | 高于基准，更用力模仿 |

负优势给的权重依然是正数，只是更小。Actor 没有像 SAC 那样采新动作、沿着 Q 对动作的梯度往高 Q 区域走。它通过加权 BC，把学习重点放在数据里的高优势动作上。

**tau 决定用什么标准挑好动作，beta 决定挑出来的好动作要模仿得多用力。** τ 控制 V 的基准。β 越大，正负优势的权重差距越大。β 取 0 时，各动作权重都是 1，相当于普通 BC。源码用 `τ = 0.7`、`β = 10`，并将指数输入上限设为 4.6，所以单条权重最大约为 99.5，避免少数高优势样本过度主导更新。

### 连续动作怎么给数据动作算 log 密度？

`iql/network.py / DatasetPolicy.log_prob()` 收到的是已经在环境量纲里的力矩。先减去 `action_bias`、除以 `action_scale`，把力矩还原到 tanh 的输出范围。为避免边界处 `atanh(±1)` 发散，代码先裁到 ±0.999，再用 `atanh` 逆变换到高斯空间。最后计算高斯 log 密度，减去 tanh 和缩放的 log Jacobian，沿动作维求和，得到形状为 `[B]` 的对数密度，与模仿权重逐条相乘。这里的动作来自数据，梯度流向高斯分布参数。

## 5. 源码走一遍：三个 Loss 和梯度边界

以下保留 `IQLAgent.learn()` 的核心 PyTorch 语句。假设 batch 已拆成五个张量。函数名沿用源码，`self` 指当前 Agent。

```python
# ① Value Loss：双目标 Q 告诉 V 数据动作的分数
with torch.no_grad():
    q = torch.minimum(self.target_q1(states, actions), self.target_q2(states, actions))
advantage = q - self.value(states)  # [B]。对 q 停梯度，保留当前 V 的梯度
value_loss = expectile_loss(advantage, tau=0.7)
self.value_optimizer.zero_grad()
value_loss.backward()
self.value_optimizer.step()

# ② Q Loss：用刚更新的 V 给同一批下一状态做 bootstrap
with torch.no_grad():
    next_v = self.value(next_states).masked_fill(terminated, 0.0)
    target = 0.1 * rewards + 0.99 * next_v  # [B]。目标固定
q_loss = F.mse_loss(self.q1(states, actions), target)
q_loss += F.mse_loss(self.q2(states, actions), target)
self.q_optimizer.zero_grad()
q_loss.backward()
self.q_optimizer.step()

# ③ Actor Loss：复用步骤 ① 算出的优势，模仿数据动作
weights = (self.advantage_scale * advantage.detach()).clamp(max=4.6).exp()
policy_loss = -(weights * self.policy.log_prob(states, actions)).mean()
self.policy_optimizer.zero_grad()
policy_loss.backward()
self.policy_optimizer.step()

# 软更新仅从在线 Q 写入目标 Q
soft_update(self.q1, self.target_q1)
soft_update(self.q2, self.target_q2)
```

有两个时点值得记住：**Q 的目标读的是更新后的 V。Actor 的权重用的是更新 V 之前算好的优势**。所以 Actor 不会在本轮重新读更新后的 Q 或 V。两张目标 Q 由在线网络复制初始化，之后按 `continuous.py / soft_update()` 混入 0.5% 的在线参数。双 Q、取较小值、目标 Q 和具体软更新比例都是本例的实现选项。IQL 的关键是分开拟合 Q 与 V，再用数据动作提取策略。

## 6. 三个设计解决了什么？

| 设计 | 解决的问题 | 设计目的 |
| --- | --- | --- |
| Expectile Regression | 均值基准容易被低质量动作拉低 | 从数据动作的 Q 里得到偏向高值的 V |
| V(s′) Bellman Backup | 新采样的 OOD 动作缺少真实反馈，Q 外推可能虚高 | 用 V 构造目标，让 Q 只在数据动作上训练 |
| Advantage Weighted BC | 普通 BC 等权模仿好动作和差动作 | 按优势提高优秀数据动作的模仿权重 |

IQL 先用离线数据训练 Q 和 V，再通过优势决定该模仿哪些记录。Actor 整个更新过程只给数据动作算似然，因此无需拿自己生成的动作询问 Critic。

## 7. IQL 和 CQL 怎么区分？

| 对比项 | CQL | IQL |
| --- | --- | --- |
| 基础架构 | SAC 风格的 Actor 与双 Q | Q、V、Actor |
| 核心设计 | Conservative Q Regularization | Expectile Regression 与优势加权 BC |
| OOD 处理 | 给现场采样的候选动作打 Q 分，再压制候选中偏高的估值 | 训练时只查询数据动作的 Q，TD 目标直接读 V |
| Actor 更新 | SAC 策略优化，通过 Q 和熵改变采样分布 | Advantage Weighted BC，提高高优势数据动作的似然 |
| 一句话 | 用保守 Loss 约束 Critic 怎样给动作打分 | 改变价值学习和策略提取方式，在数据内挑好动作 |

CQL 的 `logsumexp` 对候选分数先取指数再聚合。一个候选分数明显更高时，它就占据大部分梯度，梯度下降会重点把它往下压。源码中的候选分数还会减去提议分布的 log 密度。保守项再减掉真实数据动作的 Q，给数据动作一个向上的梯度方向，让它在候选动作面前更有竞争力。IQL 省掉这条候选采样和打分路径，OOD 问题在构造训练目标和 Actor Loss 时就被绕开了。[CQL 笔记](CQL.md)

## 8. 最后用一张图串起来

![IQL 训练流程。抽离线数据，用目标 Q 给数据动作打分，先更新 V，再用新的下一状态 V 更新在线 Q，用保存的优势更新 Actor，最后软更新目标 Q。](formulas/iql-training-flow.svg)

- **优点**：训练只查询数据动作的 Q，无需为候选动作设计采样分布或密度校正。相比等权 BC，能够优先吸收固定数据里的好行为。
- **局限**：需要数据中已有可学的好动作和足够的状态覆盖。数据内 Q 的误差仍会传给 V 和模仿权重，Actor 在部署时也可能生成数据外动作。
- **适用场景**：交互成本高、已经有固定日志或示范，且数据里混着不同质量的行为。复习时顺着这条线记：**Q 给数据动作打分 → V 学偏高基准 → V 帮 Q 做 TD → Actor 从数据中多学高优势动作。**
