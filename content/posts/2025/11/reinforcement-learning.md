---
title: "强化学习基础与算法脉络整理"
date: 2025-11-01T00:00:00+08:00
draft: false
description: "从序贯决策与马尔可夫决策过程出发，梳理强化学习基础、深度强化学习经典方法及多智能体强化学习脉络。"
tags:
  - 强化学习
  - MARL
author: BLESS
scrolltotop: true
toc: true
mathjax: true
comments: false
---

# 序贯决策问题

给电池充不充电，不能只看眼前电价。现在充多少，决定了下一轮还能放多少；等天气和负荷变了，还得再调整。下面几类问题同样需要一边接收反馈，一边做下一步决策：

- **智能电网**：在用电高峰与低谷之间安排电池充放电，天气和用电量随时变化，需要在可靠供电与运行成本之间做权衡。
- **具身智能**：机器人抓取、摆放、行走和越过障碍，地面可能打滑、物体位置存在偏差，既要安全也要稳健。
- **智能交通**：红绿灯时长需要根据车流变化动态调整，目标是在车流波动下减少等待、提高通行效率。
- **自动驾驶**：决定何时跟车、换道或并线，周围车辆行为难以完全预测，需要在安全与效率之间取得平衡。
- **策略游戏**：在对抗或经营类游戏中，何时发展、何时进攻会影响后续局势，地图与对手策略变化带来不确定性。

这类问题统称为**序贯决策（Sequential Decision Making）**。当前动作会影响后续状态，结果又受环境波动、噪声或其他参与者影响，因此必须根据陆续获得的反馈，在眼前收益与长期回报之间做取舍。

随机过程、动态规划和博弈论都能用来分析这类问题。**强化学习（Reinforcement Learning, RL）**关注的是如何从数据中学习策略，使智能体的长期累计回报尽可能高。数据既可以来自智能体与环境的实时交互，也可以事先收集好。阅读后面的蒙特卡洛法、时序差分法和策略梯度时，可以始终抓住两条主线：**拿什么估计回报，又拿什么更新策略**。

# 马尔可夫决策过程

## 从试错到反馈

强化学习中的试错思想可追溯至行为主义心理学，例如桑代克（Thorndike）的效果定律和斯金纳（Skinner）的操作性条件反射。用最直白的话说，行为的结果会影响下次是否继续这么做，通过反复试错逐步调整行为。数学建模时，需要把这一过程精确刻画出来：什么算状态，动作会带来什么状态变化，反馈（奖励）又该如何计算。

## 状态、动作和价值

**马尔可夫性质（Markov Property）**可以理解为「当前状态已经包含了预测下一步所需的全部历史信息」。一旦知道了当前状态和动作，就不再需要回溯此前的整条轨迹。20 世纪初，Andrey Markov 用马尔可夫链描述系统的随机演化；在此基础上加入智能体可选的动作与相应的奖励，便构成了**马尔可夫决策过程（MDP）**。Richard Bellman 在 1957 年的《动态规划》中系统讨论了如何用递归关系求解这类序贯决策问题。

这里用离散时间的五元组 \((S, A, P, R, \gamma)\) 来描述 MDP：

- **状态空间 \(S\)**：环境可能处于的所有状态集合。
- **动作空间 \(A\)**：智能体可选的动作集合。
- **转移函数 \(P(s' \mid s, a)\)**：在状态 \(s\) 采取动作 \(a\) 后，转移到下一状态 \(s'\) 的概率。
- **奖励函数 \(R(s, a, s')\)**：完成一次转移后获得的即时奖励。按具体问题也可简化为只依赖当前状态和动作的 \(R(s, a)\)，或只依赖到达状态的 \(R(s')\)。
- **折扣因子 \(\gamma \in [0, 1]\)**：决定远期奖励打多少折。晚 \(k\) 步拿到的同一笔奖励，折算到当前只按 \(\gamma^k\) 倍计算。有限时域或存在必然终止条件时可以取 \(\gamma = 1\)；平均回报则是另一种优化目标。下文默认 \(\gamma \in [0, 1)\)。

折扣因子一方面决定策略的视野：\(\gamma \to 0\) 时几乎只看眼前，\(\gamma \to 1\) 时远期奖励占有更高比重。另一方面，在 \(\gamma \in [0, 1)\) 的设定下，贝尔曼期望算子构成压缩映射，便于在理论上保证收敛。此外，未来奖励也可能因任务提前终止而无法获得（例如游戏一输，后续奖励全部归零），折扣因子也在一定程度上刻画了这种未来不确定性。

智能体的目标是寻找长期折扣回报最大的策略。我们先固定一套策略 \(\pi\)，衡量它能拿到多少回报：**状态价值函数（State-Value Function）**将从当前状态出发的期望回报拆解为即时奖励加上折扣后的后续价值，即**贝尔曼期望方程（Bellman Expectation Equation）**：

$$
\begin{aligned}
V^{\pi}(s) &= \mathbb{E}_{a \sim \pi(\cdot \mid s),\, s' \sim P(\cdot \mid s, a)}\big[R(s,a,s') + \gamma V^{\pi}(s')\big] \\
&= \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^{\pi}(s') \,\big]
\end{aligned}
$$

状态价值需要对策略 \(\pi\) 在状态 \(s\) 下所有可能动作取平均。如果第一步的动作 \(a\) 已经指定，只需对可能到达的下一状态取平均，便得到**动作价值函数（Action-Value Function）**，也称 Q 函数：

$$
\begin{aligned}
Q^{\pi}(s,a) &= \sum_{s'} P(s' \mid s,a)\, \Big[\, R(s,a,s') + \gamma \sum_{a'} \pi(a' \mid s')\, Q^{\pi}(s',a') \,\Big] \\
             &= \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^\pi(s') \,\big]
\end{aligned}
$$

它衡量的是：从状态 \(s\) 先执行动作 \(a\)，随后继续遵循策略 \(\pi\) 行动，预期能获得的累计折扣回报。

若每一步都选择价值最高的动作，便得到**最优状态价值** \(V^*\) 和**最优动作价值** \(Q^*\)，满足**贝尔曼最优方程（Bellman Optimality Equation）**：

$$
V^{*}(s) = \max_a \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^{*}(s') \,\big]
= \max_a Q^*(s, a)
$$

算最优动作价值时，当前动作 \(a\) 已指定，从下一状态 \(s'\) 开始再取最优：

$$
Q^{*}(s,a) = \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma \max_{a'} Q^{*}(s',a') \,\big]
= \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^*(s') \,\big]
$$

得到 \(Q^*\) 后可直接挑选价值最高的动作；若只有 \(V^*\)，则还需借助转移概率和奖励模型往前推算一步。两种方式导出的是同一个最优贪心策略 \(\pi^*\)：

$$
\pi^*(s) = \arg\max_{a \in A(s)} Q^*(s, a) = \arg\max_{a \in A(s)} \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^*(s') \,\big]
$$

其中 \(A(s)\) 表示状态 \(s\) 下的合法动作集合。接下来我们看在环境模型已知时，如何用动态规划求解 \(V^*\) 或提取最优策略。

## 动态规划求解

Bellman 在 1957 年已用动态规划研究这类序贯决策问题；1960 年，Ronald Howard 出版《动态规划与马尔可夫过程》，系统提出了**价值迭代（Value Iteration）**和**策略迭代（Policy Iteration）**。以下两种方法均假设转移概率 \(P\) 和奖励函数 \(R\) 完全已知。

### 值迭代（Value Iteration）

当状态和动作空间可枚举时，值迭代直接利用贝尔曼最优方程迭代更新每个状态的价值：

1. 初始化价值函数 \(V(s)\) 为任意值（通常全设为 0）。
2. 对每个状态 \(s \in S\)，执行更新：

   $$
   V(s) \leftarrow \max_a \sum_{s'} P(s' \mid s,a) \big[R(s,a,s') + \gamma V(s')\big]
   $$

   每次迭代中，当前估计与最优价值函数 \(V^*\) 之间的最大误差都会按因子 \(\gamma\) 收缩。
3. 重复上述步骤直至价值函数变化小于预设阈值，理论上无限次迭代后收敛至 \(V^*\)。
4. 提取最优策略：\(\pi^*(s) = \arg\max_a Q^*(s,a)\)，其中 \(Q^*(s,a)\) 由 \(V^*\) 往前推算一步得到。

贝尔曼最优算子的压缩映射性质保证了该迭代必然收敛到唯一不动点 \(V^*\)。

### 策略迭代（Policy Iteration）

策略迭代则在**策略评估**与**策略改进**之间交替进行：

1. 初始化任意初始策略 \(\pi\)。
2. **策略评估（Policy Evaluation）**：固定策略 \(\pi\)，利用贝尔曼期望方程迭代求解当前策略的价值函数 \(V^\pi\)（或 \(Q^\pi\)）：

   $$
   V^{\pi}(s) \leftarrow \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^{\pi}(s') \,\big]
   $$

3. **策略改进（Policy Improvement）**：基于评估出的价值函数进行贪心选择，生成新策略 \(\pi'\)：

   $$
   \pi'(s) = \arg\max_a Q^\pi(s,a) = \arg\max_a \sum_{s'} P(s' \mid s,a)\, \big[\, R(s,a,s') + \gamma V^{\pi}(s') \,\big]
   $$

4. 重复步骤 2 和 3，直至策略不再发生变化（即收敛到 \(\pi^*\)）。

当环境模型未知时，更新公式里的转移概率 \(P(s' \mid s, a)\) 无法直接计算。后面的蒙特卡洛法和时序差分法，核心都是在探索如何用实际采样经验填补这一空缺。

## 参考文献

- Markov, A. A. (1906). Extension of the law of large numbers to dependent events. [Original in Russian]. [首次将大数定律扩展至依赖序列，开创马尔可夫链理论]
- Bellman, R. (1952). On the theory of dynamic programming. *Proceedings of the National Academy of Sciences*. [首次提出动态规划与最优性原理，递归求解序贯决策]
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press. [系统化动态规划与贝尔曼方程，奠定值迭代与策略迭代框架]
- Howard, R. A. (1960). *Dynamic Programming and Markov Processes*. MIT Technology Press. [正式命名并系统化 MDP，推广策略迭代与价值迭代的工程方法]
- Shapley, L. S. (1953). Stochastic Games. *Proceedings of the National Academy of Sciences*. [提出随机博弈，建立零和情形下的值与均衡存在性]

# 蒙特卡洛法

不知道环境模型时，可以按给定策略与环境交互若干回合，直接用实测得到的累计回报估计价值函数。Richard Sutton 和 Andrew Barto 在经典教材中系统整理了这类**蒙特卡洛（Monte Carlo, MC）**预测与控制方法。

## 蒙特卡洛预测：估计 \(V^\pi\)

先按策略 \(\pi\) 跑完若干完整回合。一个**回合（Episode）**是从初始状态走到终止状态的完整轨迹，记录沿途每一步的状态、动作和奖励。将从某个状态 \(s\) 出发的实际累计折扣回报取平均，就能估计 \(V^\pi(s)\)。若同一回合内多次经过状态 \(s\)，可以只统计第一次，也可以每次访问都纳入统计。

**首次访问 MC（First-Visit MC）**只使用每个回合中第一次访问状态 \(s\) 时的回报。记从时间步 \(t\) 起算的累计折扣回报为 \(G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}\)。若第 \(i\) 个回合中 \(s\) 首次出现于时刻 \(t_{\mathrm{FV}}^{(i)}(s)\)，则估计式为：

$$
V^\pi(s) \approx \frac{1}{N_{\mathrm{FV}}(s)} \sum_{i=1}^{N_{\mathrm{FV}}(s)} G_{t_{\mathrm{FV}}^{(i)}(s)}
$$

**每次访问 MC（Every-Visit MC）**则把每个回合中状态 \(s\) 的所有访问时刻全部计入。若第 \(i\) 个回合中 \(s\) 的访问时刻集合为 \(\{t_{1}^{(i)}(s), \dots, t_{m_i}^{(i)}(s)\}\)，分母即为总访问次数：

$$
V^\pi(s) \approx \frac{1}{\sum_i m_i} \sum_i \sum_{j=1}^{m_i} G_{t_{j}^{(i)}(s)}
$$

实际实现时无需保存所有历史回报再重新求均值。每当一个回合结束，可以用增量式公式把新观测到的回报逐步融进 \(V^\pi(s)\) 的估计中：

$$
N(s) \leftarrow N(s) + 1, \quad V^\pi(s) \leftarrow V^\pi(s) + \frac{G_{t_j} - V^\pi(s)}{N(s)}
$$

若环境处于非平稳状态，可以将按访问次数 \(N(s)\) 递减的步长替换为固定学习率 \(\alpha\)，使近期样本始终保持一定权重。

## 蒙特卡洛控制：估计 \(Q^\pi\)

仅有状态价值 \(V^\pi\) 而不知道环境模型时，无法直接比较当前状态下不同动作的优劣。因此，蒙特卡洛控制转而直接估计动作价值 \(Q^\pi(s, a)\)，再据此改进策略。与状态价值类似，可用首次访问均值估计：

$$
Q(s, a) \approx \frac{1}{N_{\mathrm{FV}}(s,a)} \sum_{i=1}^{N_{\mathrm{FV}}(s,a)} G_{t^{(i)}(s,a)}
$$

或采用增量式更新：

$$
N(s,a) \leftarrow N(s,a) + 1, \quad Q(s, a) \leftarrow Q(s, a) + \frac{G_{t_j} - Q(s, a)}{N(s,a)}
$$

只有实际采到某个动作，才能获得它的回报样本。因此，蒙特卡洛控制需要解决两个关键问题：**用什么策略采集数据，以及如何保证未被尝试过的动作也有机会被选中**。

## 蒙特卡洛法搜索最优策略

### 探索机制

若一开始就对当前估计的 \(Q\) 值采取完全贪心策略，智能体很容易陷入局部循环，反复选择少数几个动作。即便 MC 能把当前策略的价值估准，也缺乏数据去评估那些从未尝试过的状态-动作对 \((s, a)\)。**GLIE（Greedy in the Limit with Infinite Exploration）**条件要求：所有状态-动作对 \((s, a)\) 均被访问无穷多次，同时策略在时间极限下收敛为贪心策略。

常见探索策略包括：

1. **探索起点（Exploring Starts）**：每个回合从随机采样的 \((s, a)\) 起点出发，理论上能保证全覆盖，但在多数实际物理系统中难以实现。
2. **\(\varepsilon\)-贪心策略（\(\varepsilon\)-greedy / \(\varepsilon\)-soft）**：

   $$
   \pi(a \mid s) = \begin{cases}
   1 - \varepsilon + \dfrac{\varepsilon}{|\mathcal{A}|}, & a = \arg\max_{a'} Q(s,a') \\[6pt]
   \dfrac{\varepsilon}{|\mathcal{A}|}, & \text{otherwise}
   \end{cases}
   $$

   其中 \(|\mathcal{A}|\) 为动作空间大小，\(\varepsilon \in (0, 1)\) 为探索率。该策略为所有非最优动作保留了均等的探索概率，且概率之和保持为 1。若选取满足 \(\varepsilon_t > 0\)、\(\varepsilon_t \to 0\) 且 \(\sum_{t=1}^{\infty} \varepsilon_t = \infty\) 的衰减序列（如 \(\varepsilon_t = \frac{c}{c+t}\)），即可满足 GLIE 条件。

3. **置信上界（UCB）算法**：综合考虑当前价值估计与访问次数带来的不确定性：

   $$
   I_t(s,a) = \hat{Q}_t(s,a) + c \sqrt{\frac{\ln N_t(s)}{N_t(s,a) + 1}}, \quad a_t = \arg\max_a I_t(s,a)
   $$

   其中 \(\hat{Q}_t(s,a)\) 为当前价值估计，\(N_t(s)\) 为状态 \(s\) 的总访问次数，\(N_t(s,a)\) 为在状态 \(s\) 下选择动作 \(a\) 的次数，\(c > 0\) 控制探索权重。当某个动作访问较少时，根号项增大，从而鼓励探索。

### 同策略与异策略

在强化学习中，负责与环境交互采集数据的策略称为**行为策略（Behavior Policy）\(\mu\)**，而我们真正希望评估或优化的策略称为**目标策略（Target Policy）\(\pi\)**。两者相同称为**同策略（On-policy）**，不同则称为**异策略（Off-policy）**。

- **同策略（\(\mu = \pi\)）**：样本直接由待学习的策略产生。利用 \(\pi\) 采集的轨迹估计 \(Q^\pi\) 后，直接用 \(\varepsilon\)-贪心等方式改进 \(\pi\) 自身。
- **异策略（\(\mu \neq \pi\)）**：直接对 \(\mu\) 产生的回报求平均，得到的只是 \(Q^\mu\)。若要利用 \(\mu\) 的历史数据去估计目标策略的 \(Q^\pi\)，则需要引入**重要性采样（Importance Sampling）**来修正两个策略之间的分布差异。

整回合的重要性采样通过比较两个策略生成同一段轨迹的概率比来计算权重：

$$
\rho_{t:T-1} = \prod_{k=t}^{T-1} \frac{\pi(a_k \mid s_k)}{\mu(a_k \mid s_k)}
$$

从时刻 \(t\) 到回合结束 \(T-1\)，逐时刻计算目标策略与行为策略选择同一动作的概率之比并连乘，得到整段轨迹的校正权重。

带重要性采样权重的增量更新式为：

$$
Q^\pi(s_t,a_t) \leftarrow Q^\pi(s_t,a_t) + \alpha\, \rho_{t:T-1}\, \big(G_t^{\mu} - Q^\pi(s_t,a_t)\big)
$$

不过，连乘概率比往往会导致极高的方差；实践中也常采用归一化重要性采样，或转向不依赖整条轨迹连乘的时序差分方法。

### 同策略 MC 控制（\(\varepsilon\)-soft）

可视为值迭代的蒙特卡洛版本，在保持探索的同时逐步改进当前策略：

- 使用当前 \(\varepsilon\)-soft 策略 \(\pi\) 采样完整回合，更新 \(Q\) 值估计；
- 基于最新 \(Q\) 值对 \(\pi\) 进行 \(\varepsilon\)-贪心策略改进。

在 GLIE 条件下，该过程收敛至最优 \(\varepsilon\)-soft 策略。

### 异策略 MC 控制（重要性采样）

可视为策略迭代的蒙特卡洛版本：

- 使用探索性的行为策略 \(\mu\) 采样回合，利用重要性采样权重更新目标策略的 \(Q\) 值估计；
- 令目标策略 \(\pi(\cdot \mid s)\) 对 \(Q\) 保持完全贪心改进；
- 需满足**覆盖性条件（Coverage）**：凡是目标策略可能选择的动作（\(\pi(a \mid s) > 0\)），行为策略也必须有非零概率采到（\(\mu(a \mid s) > 0\)）。

该方法允许复用安全策略或历史日志数据进行学习，适合受限控制与离线数据场景。

## 参考文献

- Metropolis, N., & Ulam, S. (1949). The Monte Carlo Method. *Journal of the American Statistical Association*. [首次提出蒙特卡洛方法，用随机采样近似积分与复杂过程]
- Hammersley, J. M., & Handscomb, D. C. (1964). *Monte Carlo Methods*. Methuen. [系统化蒙特卡洛方法与方差降低技术]
- Rubinstein, R. Y. (1981). *Simulation and the Monte Carlo Method*. Wiley. [蒙特卡洛仿真与重要性采样、置信估计的经典著作]
- Sutton, R. S., & Barto, A. G. (1998). *Reinforcement Learning: An Introduction*. MIT Press. [系统化 MC 预测与控制、探索起点、首次/每次访问]
- Precup, D. (2000). *Eligibility Traces for Off-Policy Policy Evaluation*. Ph.D. thesis, University of Massachusetts Amherst. [系统讨论 off-policy MC 与重要性采样]
- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*. [提出 UCB1 并给出有限时间遗憾上界]

# 时序差分法

蒙特卡洛法必须等到整个回合结束、拿到完整累计回报 \(G_t\) 后才能更新价值。回合越长，累计回报的方差往往越大；如果任务本身是持续进行的（没有终止状态），MC 甚至无法直接应用。**时序差分法（Temporal Difference, TD）**只需往前走一步即可更新：已经观测到的即时奖励用实测值，后续的远期回报则先用下一状态的当前价值估计来替代。

## TD(0) 预测：估计 \(V^\pi\)

TD(0) 是最基础的单步时序差分算法。在状态 \(S_t\) 执行动作 \(A_t\) 并获得即时奖励 \(R_{t+1}\) 与下一状态 \(S_{t+1}\) 后，立即更新：

$$
V(S_t) \leftarrow V(S_t) + \alpha\, \big[\, R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \,\big]
$$

其中：

- \(V(S_t)\)：状态 \(S_t\) 的当前价值估计；
- \(\alpha\)：学习率，控制更新步长；
- \(R_{t+1} + \gamma V(S_{t+1})\)：**TD 目标（TD Target）**；
- \(\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\)：**TD 误差（TD Error）**。

更新规则可简写为：

$$
V(S_t) \leftarrow V(S_t) + \alpha\, \delta_t
$$

与 MC 使用无偏但高方差的真实回报 \(G_t\) 不同，TD(0) 使用包含当前估计值的 TD 目标进行更新。这种**用已有估计来更新另一估计**的做法称为**自举（Bootstrapping）**。虽然下一状态的价值估计在初期存在偏差，但 TD 目标的方差显著低于整回合回报，且支持在线单步实时学习。

## TD 控制

### SARSA 与 Q-learning 的核心差异

SARSA 和 Q-learning 的更新公式仅在「如何选取下一状态的动作价值」上有所不同，但这一区别决定了前者在评估当前含探索的策略，后者则直接逼近最优价值函数。

| 特性         | SARSA                                                             | Q-learning                                                                |
| :----------- | :---------------------------------------------------------------- | :------------------------------------------------------------------------ |
| **更新公式** | \(Q(S,A) \leftarrow Q(S,A) + \alpha[R + \gamma Q(S',A') - Q(S,A)]\) | \(Q(S,A) \leftarrow Q(S,A) + \alpha[R + \gamma \max_{a} Q(S',a) - Q(S,A)]\) |
| **TD 目标**  | \(R + \gamma Q(S', A')\)（采用实际执行的下一动作）                  | \(R + \gamma \max_{a} Q(S', a)\)（采用下一状态的最大 Q 值估计）             |
| **策略性质** | **同策略（On-policy）**                                           | **异策略（Off-policy）**                                                  |
| **理论对应** | 策略迭代的 TD 版本                                                | 值迭代的 TD 版本                                                          |
| **核心思想** | 评估**当前策略**（计入探索风险），行为相对稳健                    | 直接逼近**最优价值** \(Q^*\)，更新激进贪心                                  |
| **收敛性**   | 满足 GLIE 条件下收敛至最优策略                                    | 满足 GLIE 条件下收敛至最优策略                                            |
| **优缺点**   | 路线更安全（会规避探索跌落风险），无最大化偏差，但收敛通常较慢    | 理论收敛快，但存在最大化高估偏差，对探索期风险不敏感                      |

### SARSA 详解

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\, \big[\, R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \,\big]
$$

- **执行流程**：按当前策略（如 \(\varepsilon\)-greedy）选择动作 \(A_t\)，执行后获得 \(R_{t+1}\) 和 \(S_{t+1}\)；再按同一策略选出下一动作 \(A_{t+1}\)；用 \(R_{t+1} + \gamma Q(S_{t+1}, A_{t+1})\) 更新 \(Q(S_t, A_t)\)，随后令 \((S_t, A_t) \leftarrow (S_{t+1}, A_{t+1})\) 进入下一步。
- **为何不用 \(\max\)**：SARSA 的目的是评估当前含探索噪声策略的真实期望价值。例如在悬崖行走（Cliff Walking）任务中，因为探索动作有可能导致掉下悬崖，SARSA 会主动学出一条远离悬崖边缘的安全路径。

### Q-learning 详解

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\, \big[\, R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t) \,\big]
$$

- **执行流程**：按行为策略（如 \(\varepsilon\)-greedy）选择并执行 \(A_t\)，获得 \(R_{t+1}\) 和 \(S_{t+1}\)；更新目标直接取下一状态 \(S_{t+1}\) 的最大 Q 值 \(\max_a Q(S_{t+1}, a)\)，与下一步实际执行的探索动作无关。
- **为何用 \(\max\)**：Q-learning 直接依据贝尔曼最优方程 \(V^*(S') = \max_a Q^*(S',a)\) 逼近最优动作价值 \(Q^*\)，训练完成后直接取贪心策略即可。

## 参考文献

- Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3(1), 9–44. [开创 TD 方法，提出 TD(\(\lambda\)) 与自举思想]
- Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. Ph.D. thesis, University of Cambridge. [首次提出 Q-learning，并证明其在适当条件下的收敛性]
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3-4), 279–292. [Q-learning 的期刊奠基文献]
- Rummery, G. A., & Niranjan, M. (1994). *On-line Q-learning using connectionist systems*. Technical Report CUED/F-INFENG/TR 166, Cambridge University. [提出 SARSA 算法，给出同策略增量控制]

# 用函数近似价值

前面的表格法（Tabular Methods）需要为每个状态-动作对单独存储一个 \(Q(s, a)\) 表项。一旦状态空间变大，表格就彻底失效了：国际象棋的状态数约 \(10^{47}\)，围棋更是超过 \(10^{170}\)，连续状态空间更是无法枚举。**函数逼近（Function Approximation）**改用带参数 \(w\) 的参数化函数 \(\hat{v}(s, w)\) 或 \(\hat{q}(s, a, w)\) 来拟合价值，从而将已见过状态的经验泛化到未见过的状态。

其代价是理论收敛性大幅变弱——尤其是当**异策略（Off-policy）、自举（Bootstrapping）和函数逼近（Function Approximation）**三者同时出现时，极易引发训练发散，也就是常说的**「死亡三角（Deadly Triad）」**。

## 梯度下降与半梯度 TD

值函数逼近的目标是最小化真实价值 \(v_\pi(S_t)\) 与近似输出 \(\hat{v}(S_t, w)\) 之间的**均方价值误差（MSVE）**：

$$
L(w) = \mathbb{E}_\pi \Big[ \big(v_\pi(S_t) - \hat{v}(S_t, w)\big)^2 \Big]
$$

其中期望针对策略 \(\pi\) 访问的状态分布求取。采用梯度下降最小化该损失时，参数更新方向为负梯度方向：

$$
w \leftarrow w - \alpha\, \nabla_w L(w)
$$

由于强化学习中无法直接获得真实价值函数 \(v_\pi(s)\)，实际训练通常使用随机梯度下降（SGD），用样本目标 \(U_t\)（来自 MC 回报或 TD 目标）替代真实价值，定义单样本损失 \(\frac{1}{2}\big(U_t - \hat{v}(S_t, w)\big)^2\)，对 \(w\) 求导后得到更新式：

$$
w_{t+1} \leftarrow w_t + \alpha \big(U_t - \hat{v}(S_t, w_t)\big) \nabla_w \hat{v}(S_t, w_t)
$$

根据目标 \(U_t\) 是否依赖当前参数 \(w\)，梯度更新分为两类：

- **真梯度（True Gradient）**：当 \(U_t\) 是无偏样本（如 MC 回报 \(G_t\)）且不依赖当前参数 \(w\) 时，上述更新即为标准的随机梯度下降。
- **半梯度（Semi-gradient）**：当 \(U_t\) 为自举目标（如 TD 目标 \(R_{t+1} + \gamma \hat{v}(S_{t+1}, w)\)）时，\(U_t\) 本身依赖参数 \(w\)，但求导时只对预测项 \(\hat{v}(S_t, w)\) 求梯度，将目标 \(U_t\) 视为常数。半梯度法在线性同策略设定下通常稳定，但在异策略下可能发散。

以 TD 目标为例，状态价值与动作价值的半梯度更新分别为：

$$
\delta_t = R_{t+1} + \gamma V_w(S_{t+1}) - V_w(S_t), \quad w \leftarrow w + \alpha\, \delta_t\, \nabla_w V_w(S_t)
$$

$$
\delta_t = R_{t+1} + \gamma \widetilde{Q}_w(S_{t+1}, A_{t+1}) - Q_w(S_t, A_t), \quad w \leftarrow w + \alpha\, \delta_t\, \nabla_w Q_w(S_t, A_t)
$$

其中 \(\widetilde{Q}_w\) 依算法取 \(Q_w(S_{t+1}, A_{t+1})\)（SARSA）或 \(\max_a Q_w(S_{t+1}, a)\)（Q-learning）。

## 线性函数与神经网络

线性函数近似用一组权重对人工设计的特征向量做加权求和，结构简单且具备较好的理论分析性质。但在图像、机器人控制等复杂任务中，状态与长期价值之间存在高度非线性关系，简单特征的线性组合难以胜任。

引入神经网络作为非线性函数逼近器，便进入了**深度强化学习（Deep RL）**的范畴：

- **状态价值网络**：输入状态 \(s\)，输出标量价值估计 \(\hat{V}(s; w)\)。
- **动作价值网络**：离散动作场景下，通常输入状态 \(s\)，一次性输出所有可用动作的 Q 值向量 \(\hat{Q}(s, \cdot; w)\)；也可将 \((s, a)\) 拼接作为输入，输出对应动作状态的标量价值。

## 深度强化学习的训练挑战

直接用神经网络配合 Q-learning 进行训练极易崩溃，核心原因来自两方面：

1. **样本相关性与非平稳分布**：强化学习采集的是时间序列轨迹，相邻状态高度相关，且数据分布随策略更新不断变化，违背了常规监督学习中随机梯度下降所需的**独立同分布（i.i.d.）**假设。
2. **移动目标（Moving Target）**：TD 目标 \(R + \gamma \max_{a'} \hat{Q}(S', a'; w)\) 依赖于正在更新的网络参数 \(w\)。每次参数更新都会导致目标值同步跳动，如同「追逐自己的尾巴」，容易引起剧烈震荡甚至发散。

## 参考文献

- Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*. [首次提出经验回放（Experience Replay）]
- Tesauro, G. (1995). Temporal difference learning and TD-Gammon. *Communications of the ACM*. [TD 与神经网络结合的早期里程碑（TD-Gammon）]
- Baird, L. C. (1995). Residual Algorithms: Reinforcement Learning with Function Approximation. *ICML*. [提出残差算法，并给出线性异策略 TD 发散的经典反例（Baird's Counterexample）]
- Tsitsiklis, J. N., & Van Roy, B. (1997). An Analysis of Temporal-Difference Learning with Function Approximation. *IEEE Transactions on Automatic Control*. [线性函数逼近下 TD 的收敛性理论分析]
- Riedmiller, M. (2005). Neural Fitted Q Iteration. *ECML*. [提出 NFQ，用批量监督学习拟合 Bellman 目标]
- Sutton, R. S., Maei, H. R., & Szepesvári, C. (2009). Fast Gradient-Descent Methods for Temporal-Difference Learning with Linear Function Approximation (GTD2/TDC). *ICML*. [解决线性函数近似下 off-policy TD 收敛问题]

# 策略梯度法

基于价值的方法在选动作时依赖 \(\arg\max_a Q(s, a)\)。一旦遇到连续动作空间，就无法逐个枚举动作，通常只能先做离散化或每步运行数值优化来求最大值。此外，基于价值的方法隐含地导出确定性策略；若遇到本身需要混合出招的博弈（如石头剪刀布），还必须额外引入随机化机制。

Ronald Williams 在 1992 年提出的 **REINFORCE** 开辟了另一条路径：**直接对策略本身参数化并做梯度优化**。将策略写成带参数 \(\theta\) 的概率分布 \(\pi_\theta(a \mid s)\)，表示在状态 \(s\) 下选择动作 \(a\) 的概率。优化目标 \(J(\theta)\) 定义为从初始状态分布出发的期望累计折扣回报：

$$
J(\theta) = V^{\pi_\theta}(s_0) = \mathbb{E}_{\pi_\theta} [G_0 \mid S_0 = s_0] = \mathbb{E}_{\pi_\theta} \left[ \sum_{t=0}^{T} \gamma^t R_{t+1} \,\middle|\, S_0 = s_0 \right]
$$

直接学习策略具备三点优势：

- 天然支持连续动作空间（可直接输出高斯分布等连续概率分布的参数）；
- 能够直接表示和学习最优随机策略；
- 策略函数本身在参数变化时往往比含 \(\arg\max\) 跳变的贪心策略更加平滑，更易收敛。

## 梯度上升法

已知目标函数 \(J(\theta)\) 对策略参数的梯度后，便可沿梯度上升方向逐步更新参数：

$$
\theta_{k+1} = \theta_k + \alpha \nabla_\theta J(\theta_k)
$$

其中 \(\theta_k\) 为第 \(k\) 步的策略参数，\(\alpha\) 为学习率，\(\nabla_\theta J(\theta_k)\) 为目标函数增长最快的方向。

## 策略梯度定理

难点在于，性能指标 \(J(\theta)\) 是整条轨迹上的期望，而策略参数 \(\theta\) 不仅影响单步动作概率，还间接改变了后续访问的状态分布。Sutton 等人在 2000 年证明的**策略梯度定理（Policy Gradient Theorem）**消除了对状态分布求导的困难，将目标函数的梯度写为简洁的期望形式：

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{\,s \sim d^{\pi_\theta},\; a \sim \pi_\theta(\cdot \mid s)}\Big[\, \nabla_\theta \log \pi_\theta(a \mid s)\; Q^{\pi_\theta}(s,a)\,\Big]
= \sum_{s} d^{\pi_\theta}(s) \sum_{a} \pi_\theta(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s,a)
$$

其中：

- \(d^{\pi}(s) = (1 - \gamma) \sum_{t=0}^{\infty} \gamma^t \Pr(S_t = s \mid \pi)\) 为策略 \(\pi\) 下的**折扣状态占用测度（Discounted State Occupancy Measure）**，可理解为策略在长期运行中各状态的折扣访问频率；
- \(\nabla_\theta \log \pi_\theta(a \mid s)\) 称为**得分函数（Score Function）**，指出了在状态 \(s\) 下提高动作 \(a\) 采样概率的参数调整方向；
- \(Q^{\pi_\theta}(s, a)\) 为动作价值，充当权重，衡量朝这个方向调整「有多大好处」。

实际训练中，我们通过交互采样轨迹样本 \((s_t, a_t)\) 构造梯度的无偏估计，执行随机梯度上升：

$$
\theta \leftarrow \theta + \alpha\, Q^{\pi_\theta}(s_t, a_t)\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

## REINFORCE

**REINFORCE** 是一种经典的蒙特卡洛策略梯度算法，直接用整回合实测的累计折扣回报 \(G_t\) 作为 \(Q^{\pi_\theta}(s_t, a_t)\) 的无偏样本估计。

其核心直觉是：若某步动作带来的后续总回报 \(G_t\) 较高，就增大该动作被选中的概率；反之则降低其概率。单步增量更新规则为：

$$
\theta \leftarrow \theta + \alpha\, G_t\, \nabla_\theta \log \pi_\theta(A_t \mid S_t)
$$

**算法流程**：

1. 初始化策略参数 \(\theta\) 和学习率 \(\alpha\)；
2. 循环每个回合：
   - 按当前策略 \(\pi_\theta\) 采样完整轨迹 \((S_0, A_0, R_1, \dots, S_{T-1}, A_{T-1}, R_T)\)；
   - 对每个时刻 \(t \in \{0, \dots, T-1\}\) 计算后续累计折扣回报 \(G_t\)；
   - 沿 \(\theta \leftarrow \theta + \alpha\, G_t\, \nabla_\theta \log \pi_\theta(A_t \mid S_t)\) 更新策略参数。

由于整回合回报 \(G_t\) 的方差通常较大（例如所有奖励均为正数时，哪怕较差的动作也会得到正权重），Williams 提出从回报中减去一个仅依赖状态的**基线函数（Baseline）\(b(S_t)\)** 来降低方差：

$$
\theta \leftarrow \theta + \alpha\, \big(G_t - b(S_t)\big)\, \nabla_\theta \log \pi_\theta(A_t \mid S_t)
$$

**为何引入基线不改变梯度期望？**
因为在策略梯度期望的内层是对动作分布 \(a \sim \pi_\theta(\cdot \mid s_t)\) 求期望，只要基线 \(b(s_t)\) 不依赖当前采样的动作 \(a\)，就可提取到求和符号之外：

$$
\mathbb{E}_{a \sim \pi_\theta} \big[b(s_t) \nabla_\theta \log \pi_\theta(a \mid s_t)\big]
= b(s_t) \sum_a \pi_\theta(a \mid s_t) \frac{\nabla_\theta \pi_\theta(a \mid s_t)}{\pi_\theta(a \mid s_t)}
= b(s_t) \nabla_\theta \underbrace{\sum_a \pi_\theta(a \mid s_t)}_{1} = 0
$$

这说明只要基线不依赖动作 \(a\)，就不会引入任何梯度偏差，同时能显著降低估计方差。实践中常训练一个状态价值网络 \(\hat{V}(s_t; w)\) 作为基线函数。

## Actor-Critic

纯蒙特卡洛策略梯度必须等回合结束才能更新，且方差较高；而时序差分方法可以单步更新且方差更低。将两者结合便得到了**行动者-评论家（Actor-Critic, AC）**架构：**Actor** 负责维护策略 \(\pi_\theta(a \mid s)\) 并与环境交互，**Critic** 负责学习价值函数 \(V_w(s)\)（或 \(Q_w(s, a)\)），为 Actor 提供低方差的更新信号。

以单步同策略 Actor-Critic 为例，其训练流程如下：

1. **行动者决策**：在状态 \(S_t\) 下，Actor 根据当前策略 \(\pi_\theta(\cdot \mid S_t)\) 采样动作 \(A_t\)；
2. **环境转移**：执行 \(A_t\)，获得即时奖励 \(R_{t+1}\) 与下一状态 \(S_{t+1}\)；
3. **评论者评估**：Critic 利用当前状态价值网络计算单步 TD 误差：

   $$
   \delta_t = R_{t+1} + \gamma V_w(S_{t+1}) - V_w(S_t)
   $$

4. **双网络更新**：
   - **Critic 更新**（半梯度 TD 最小化误差）：

     $$
     w \leftarrow w + \alpha_C\, \delta_t\, \nabla_w V_w(S_t)
     $$

   - **Actor 更新**（用 TD 误差作为优势估计指导策略更新）：

     $$
     \theta \leftarrow \theta + \alpha_A\, \delta_t\, \nabla_\theta \log \pi_\theta(A_t \mid S_t)
     $$

5. 重复步骤 1–4 直至回合结束并开启新回合。

这里，TD 误差 \(\delta_t\) 充当了**优势函数（Advantage Function）** \(A^\pi(S_t, A_t) = Q^\pi(S_t, A_t) - V^\pi(S_t)\) 的单步估计：若 \(\delta_t > 0\)，说明该动作的实际表现好于 Critic 对当前状态的平均预期，于是增大该动作概率；反之则减小其概率。后续各类 Actor-Critic 变体的核心差异，很大程度上在于**如何更准确、低方差地构造优势估计 \(\hat{A}_t\)**。

## 自然策略梯度（Natural Policy Gradient）

普通策略梯度按参数空间的欧氏距离衡量更新步长。然而，参数空间中很小的位移 \(\|\Delta \theta\|\)，有时会导致输出策略分布发生剧烈突变（例如当高斯策略的标准差 \(\sigma\) 已经很小时，均值参数的微小变动就可能让分布完全错开）。

Kakade 在 2002 年提出的**自然策略梯度（Natural Policy Gradient, NPG）**改用策略分布空间的局部几何（以 KL 散度近似）来约束更新幅度，将普通梯度乘以**Fisher 信息矩阵（Fisher Information Matrix, FIM）**的逆：

$$
\tilde{\nabla}_\theta J(\theta) = F(\theta)^{-1} \nabla_\theta J(\theta)
$$

其中 Fisher 信息矩阵定义为得分函数外积的期望（等价于对数似然海瑟矩阵的负期望）：

$$
F(\theta) = \mathbb{E}_{\,s \sim d^{\pi_\theta},\; a \sim \pi_\theta(\cdot \mid s)}\Big[\, \nabla_\theta \log \pi_\theta(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s)^\top \,\Big] = -\mathbb{E}\big[\nabla_\theta^2 \log \pi_\theta(a \mid s)\big]
$$

\(F(\theta)\) 刻画了参数扰动对策略分布变化的敏感度。用 \(F(\theta)^{-1}\) 预处理梯度，相当于在局部 KL 散度恒定的椭圆约束下寻找目标函数上升最快的方向，这一思想直接奠定了后续 TRPO 等信赖域方法的基础。

## 参考文献

- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3-4), 229–256. [提出 REINFORCE 算法，引入得分函数与基线降方差]
- Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (2000). Policy Gradient Methods for Reinforcement Learning with Function Approximation. *NeurIPS*. [证明策略梯度定理与兼容函数逼近条件]
- Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE Transactions on Systems, Man, and Cybernetics*. [早期 Actor-Critic 结构]
- Konda, V. R., & Tsitsiklis, J. N. (2000). Actor-Critic Algorithms. *NeurIPS*. [建立 Actor-Critic 的双时间尺度收敛性分析]
- Amari, S. (1998). Natural Gradient Works Efficiently in Learning. *Neural Computation*. [提出信息几何中的自然梯度理论]
- Kakade, S. M. (2002). A Natural Policy Gradient. *NeurIPS*. [将自然梯度引入策略优化]
- Peters, J., & Schaal, S. (2008). Natural Actor-Critic. *Neurocomputing*. [将自然梯度融入 Actor-Critic 框架]
- Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019). Advantage-Weighted Regression. *arXiv*. [将策略梯度更新表述为优势加权回归]

# 深度强化学习的经典方法

从 DQN 到 PPO、DDPG，现代深度强化学习的核心演进，大多围绕几个工程与理论痛点展开：**如何构造更准、更稳的价值目标，如何控制策略单步更新幅度，以及如何高效复用历史采样数据**。下面按方法族梳理这一脉络。

## 基于值的方法

### DQN

DeepMind 在 2015 年提出 **DQN（Deep Q-Network）**，成功将深度卷积神经网络与 Q-learning 结合，在 49 款 Atari 游戏上用同一套超参数与网络结构达到了接近专业人类测试者的平均水平。其训练目标为最小化均方 TD 误差（或 Huber 损失）：

$$
L(\theta) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}} \left[ \left( r + \gamma \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2 \right]
$$

DQN 针对第 4 章提到的两个训练难题引入了两项关键设计：

- **目标网络（Target Network）\(\theta^-\)**：额外维护一套参数更新较慢的目标网络专门用于计算 TD 目标，每隔固定步数再从主网络 \(\theta\) 复制参数，避免目标值随每次梯度更新剧烈跳动。
- **经验回放（Experience Replay）\(\mathcal{D}\)**：将交互得到的转移样本 \((s, a, r, s')\) 存入回放缓冲区，训练时从中随机均匀采样小批量数据，既打破了相邻样本的时间相关性，又提高了单条经验的复用率。

### C51（Categorical DQN）

普通 Q-learning 只建模未来累计回报的**期望值**。然而，两条期望回报相同的策略，其风险分布可能截然不同（例如「稳拿 10 分」与「一半概率 20 分、一半概率 0 分」）。DeepMind 在 2017 年提出的 **C51** 转而直接预测回报随机变量 \(Z(s, a)\) 的完整概率分布：

1. 预先设定回报支撑区间 \([V_{\min}, V_{\max}]\)，在区间内等距放置 \(N_{\text{atoms}} = 51\) 个固定支撑点（原子）\(z_i = V_{\min} + i \Delta z\)（\(i = 0, \dots, 50\)），网络输出每个原子上的概率分布 \(p_i(s, a; \phi)\)。
2. 利用分布式贝尔曼方程 \(Z(s, a) \stackrel{D}{=} r + \gamma Z(s', a^*)\) 进行更新：先按期望价值选出下一状态最优动作 \(a^* = \arg\max_{a'} \sum_i z_i p_i(s', a'; \phi^-)\)，再将每个原子平移缩放至 \(\tilde{z}_j = r + \gamma z_j\)。由于 \(\tilde{z}_j\) 通常不再落在原固定网格点上，需按距离比例将其概率质量投影分配到相邻的两个原子 \(z_i, z_{i+1}\) 上（越界则截断至端点），得到目标分布 \(\hat{p}(s, a)\)。
3. 使用交叉熵损失 \(L(\phi) = -\sum_{i=0}^{50} \hat{p}_i(s, a) \log p_i(s, a; \phi)\) 最小化目标分布与预测分布之间的 KL 散度。

### Rainbow DQN

DeepMind 在 2017 年将 DQN 之后两年内的六项代表性改进整合进同一框架，称为 **Rainbow DQN**，在 Atari 基准上取得了显著超越单一改进的表现：

1. **Double DQN（DDQN）**：缓解**最大化高估偏差**。标准 DQN 用同一套目标网络既选动作又估价值，容易放大随机正误差；DDQN 改用主网络选出最优动作 \(a^* = \arg\max_{a'} Q(s', a'; \theta)\)，再用目标网络评估其价值 \(Q(s', a^*; \theta^-)\)。
2. **优先经验回放（PER）**：不再均匀采样缓冲区，而是按 TD 误差绝对值 \(|\delta_t|\) 赋予样本采样优先级（误差越大说明预测越不准、信息量越大），并配合重要性采样权重修正采样分布偏移。
3. **Dueling Network**：在网络末端将特征流拆分为**状态价值支路 \(V(s)\)** 和**动作优势支路 \(A(s, a)\)**，再通过去中心化公式 \(Q(s, a) = V(s) + \big(A(s, a) - \text{mean}_{a'} A(s, a')\big)\) 合并输出，使网络在动作影响不大的状态下也能快速学习状态本身的价值。
4. **多步学习（Multi-step TD）**：用 \(n\) 步实际奖励加自举估计 \(G_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k R_{t+k+1} + \gamma^n \max_{a'} Q(S_{t+n}, a'; \theta^-)\) 替代单步 TD 目标，加速奖励信号的反向传播，在偏差与方差之间取得折中。
5. **分布式强化学习（C51）**：直接学习回报分布而非单一期望。
6. **噪声网络（Noisy Nets）**：在全连接层权重中引入可学习的参数化噪声，替代传统的动作空间均匀 \(\varepsilon\)-greedy 探索，使智能体能够根据状态自适应调节探索幅度，实现更连贯的状态相关探索。

### Agent57

针对 Rainbow 在《蒙特祖玛的复仇》等**稀疏奖励与探索困难（Hard-exploration）**游戏上依然难以突破的问题，DeepMind 在 2020 年提出了 **Agent57**，成为首个在全部 57 款 Atari 游戏上均超越人类基准的算法。其核心包含两项机制：

1. **混合内在奖励（NGU, Never Give Up）**：构造总奖励 \(r_t = r_t^{\text{ext}} + \beta \cdot r_t^{\text{int}}\)，其中内在好奇心奖励 \(r_t^{\text{int}} = R_{\text{episodic}}(s_t) \cdot \min\big(\max(R_{\text{lifelong}}(s_t), 1), L\big)\) 同时结合了**幕内新颖性**（基于当前回合记忆库，鼓励单局内探索未去过的新位置）和**终身新颖性**（基于随机网络蒸馏 RND，跨回合衡量状态的长期稀有程度）。
2. **基于 UCB 的元控制器（Meta-controller）**：不同任务与训练阶段所需的探索强度和折扣视野各不相同。Agent57 训练了一组共享主干网络、但配置了不同探索权重 \(\beta_j\) 和折扣因子 \(\gamma_j\) 的策略族，由一个非平稳 **UCB  bandit 元控制器**根据近期回报动态调度最适合当前阶段的 \((\beta_j, \gamma_j)\) 组合。

## 现代 Actor-Critic 方法

### TRPO（Trust Region Policy Optimization）

在同策略更新中，若使用旧策略 \(\pi_{\text{old}}\) 采集的数据直接最大化替代目标，一旦单步更新步长过大，新旧策略分布差异剧增，重要性采样比率就会严重失真，导致策略性能骤降。Schulman 等人在 2015 年提出的 **TRPO** 将每步策略更新表述为一个带**信赖域（Trust Region）**约束的优化问题：

$$
\begin{aligned}
\max_{\theta} \quad & \mathbb{E}_{s \sim d^{\pi_{\text{old}}},\, a \sim \pi_{\text{old}}} \left[ \frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)} A^{\pi_{\text{old}}}(s, a) \right] \\
\text{s.t.} \quad & \mathbb{E}_{s \sim d^{\pi_{\text{old}}}} \big[ D_{\mathrm{KL}}\big(\pi_{\text{old}}(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big) \big] \le \delta
\end{aligned}
$$

为了在神经网络上高效求解，TRPO 对目标函数做一阶泰勒展开（记梯度为 \(g\)），对平均 KL 散度做二阶泰勒展开（近似为 Fisher 信息矩阵 \(F\) 诱导的二次型 \(\frac{1}{2}\Delta\theta^\top F \Delta\theta\)），从而得到解析更新方向与步长：

$$
\Delta \theta = \sqrt{\frac{2\delta}{g^\top F^{-1} g}} (F^{-1} g)
$$

实际实现中，TRPO 借助共轭梯度法近似计算 \(F^{-1}g\)（避免显式求逆），再配合线性搜索确保新策略严格满足 KL 约束且替代目标单调提升。

### A2C / A3C 与 GAE

DeepMind 在 2016 年提出异步并行的 **A3C（Asynchronous Advantage Actor-Critic）**，OpenAI 随后在 2017 年提出同步批量版本 **A2C**，验证了多环境并行采样配合同步 GPU 批量更新同样高效且实现更简洁。两者通常搭配网络特征层共享、策略熵正则（鼓励探索）以及**广义优势估计（GAE）**。

在介绍 GAE 之前，先看 **\(n\) 步回报与 \(\mathrm{TD}(\lambda)\)**：单步 TD 偏差较大但方差小，蒙特卡洛无偏但方差大。\(\mathrm{TD}(\lambda)\) 通过参数 \(\lambda \in [0, 1]\) 对所有 \(n\) 步 TD 目标做几何加权平均：\(G_t^\lambda = (1 - \lambda)\sum_{n=1}^{\infty} \lambda^{n-1} G_{t:t+n}\)。

**广义优势估计（Generalized Advantage Estimation, GAE）**将同样的指数加权思想应用到单步 TD 误差序列 \(\delta_t = R_{t+1} + \gamma V_w(S_{t+1}) - V_w(S_t)\) 上：

$$
\hat{A}_t^{\mathrm{GAE}(\gamma, \lambda)} = \sum_{k=0}^{\infty} (\gamma \lambda)^k \delta_{t+k} = (1 - \lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_t^{(n)}
$$

当 \(\lambda = 0\) 时退化为单步 TD 误差 \(\delta_t\)；当 \(\lambda = 1\) 时退化为蒙特卡洛优势估计。通过调节 \(\lambda\)，GAE 能够在偏差与方差之间实现平滑权衡。

### PPO（Proximal Policy Optimization）

TRPO 虽然理论性质良好，但二阶共轭梯度求解和约束检查在复杂网络上实现繁琐、计算开销大。OpenAI 在 2017 年提出的 **PPO** 用一阶裁剪目标函数替代了显式的 KL 散度约束，成为当前最通用的强化学习基线算法之一。

记新旧策略的概率比率为 \(r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}\)，**PPO-Clip** 的目标函数为：

$$
L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min\Big( r_t(\theta)\hat{A}_t,\; \mathrm{clip}\big(r_t(\theta), 1 - \epsilon, 1 + \epsilon\big)\hat{A}_t \Big) \Big]
$$

其机制非常直观：

- 当 \(\hat{A}_t > 0\)（好动作）时，目标鼓励增大 \(r_t(\theta)\)，但一旦超过 \(1 + \epsilon\) 就被截断，不再继续提供梯度激励；
- 当 \(\hat{A}_t < 0\)（差动作）时，目标鼓励减小 \(r_t(\theta)\)，但低于 \(1 - \epsilon\) 后同样停止提供更新动力。

通过这种「双边截断 + 取最小值」的设计，PPO 仅用标准一阶优化器（如 Adam）即可在多轮小批量更新中将策略变化控制在合理范围内，超参数少且鲁棒性极强。

### ACKTR

OpenAI 在 2017 年提出的 **ACKTR** 则保留了自然梯度框架，利用 **K-FAC（Kronecker-Factored Approximate Curvature）** 对神经网络各层的 Fisher 信息矩阵做 Kronecker 积分解近似，从而以接近一阶优化的计算成本实现二阶自然梯度更新。

## 确定性策略梯度与连续控制

### DDPG

2014 年 Silver 等人证明了**确定性策略梯度定理（DPG）**：对于确定性策略 \(a = \mu_\theta(s)\)，目标函数对策略参数的梯度无需对动作空间积分，可直接通过链式法则由 Critic 对动作的梯度传导得到：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{s \sim \rho^{\mu}} \Big[ \nabla_\theta \mu_\theta(s)\, \nabla_a Q^{\mu_\theta}(s, a) \big|_{a = \mu_\theta(s)} \Big]
$$

DeepMind 在 2015 年将其与 DQN 的**经验回放**和**目标网络**结合，提出了适用于连续动作空间的异策略算法 **DDPG**：

- **四网络结构**：维护主 Actor \(\mu_\theta\)、目标 Actor \(\mu_{\theta'}\)、主 Critic \(Q_\phi\) 和目标 Critic \(Q_{\phi'}\)。
- **Critic 更新**：利用目标网络构造回归目标 \(y_i = r_i + \gamma Q_{\phi'}\big(s'_i, \mu_{\theta'}(s'_i)\big)\)，最小化均方 TD 误差。
- **Actor 更新**：沿 \(\frac{1}{N}\sum_i \nabla_a Q_\phi(s_i, a)\big|_{a=\mu_\theta(s_i)} \nabla_\theta \mu_\theta(s_i)\) 做梯度上升，让输出动作朝着使 Q 值增大的方向移动。
- **软更新（Soft Update）与探索**：目标网络采用滑动平均慢速跟踪主网络：\(\theta' \leftarrow \tau \theta + (1 - \tau)\theta'\)（\(\tau \ll 1\)）。由于策略本身是确定性的，采集数据时需在输出动作上额外叠加高斯噪声或 OU 噪声进行探索。

### TD3（Twin Delayed DDPG）

Fujimoto 等人在 2018 年针对 DDPG 中严重的函数逼近误差与 Q 值高估问题提出了 **TD3**，引入三项改进：

1. **截断双 Q 网络（Clipped Double Q-learning）**：独立训练两套 Critic 网络，计算 TD 目标时取两个目标 Critic 估计值的较小者 \(\min_{j=1,2} Q_{\phi'_j}(s', \tilde{a}')\)，有效抑制最大化高估偏差。
2. **延迟策略更新（Delayed Policy Updates）**：Critic 每步更新，而 Actor 和目标网络每隔 \(d\) 步（如每 2 步）才更新一次，等价值估计充分收敛后再调整策略，避免在噪声价值面上震荡。
3. **目标策略平滑（Target Policy Smoothing）**：在目标 Actor 输出的动作上叠加裁剪后的微弱高斯噪声 \(\tilde{a}' = \mathrm{clip}\big(\mu_{\theta'}(s') + \mathrm{clip}(\epsilon, -c, c), a_{\min}, a_{\max}\big)\)，防止 Critic 在个别尖峰动作上过拟合。

### SAC（Soft Actor-Critic）

UC Berkeley 在 2018 年提出的 **SAC** 将**最大熵强化学习（Maximum Entropy RL）**引入异策略连续控制。与仅最大化累计奖励不同，SAC 同时最大化策略的期望熵，使智能体在拿到高回报的同时保持动作多样性与鲁棒性：

$$
J(\pi) = \sum_{t=0}^{T} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi} \Big[ r(s_t, a_t) + \alpha \mathcal{H}\big(\pi(\cdot \mid s_t)\big) \Big]
$$

SAC 包含三项核心机制：

- **重参数化技巧（Reparameterization Trick）**：由于策略是随机分布，为使梯度能从 \(Q(s, a)\) 反向传播回策略参数 \(\phi\)，SAC 将动作采样改写为确定性函数加外部标准高斯噪声：\(a_\phi(s, \epsilon) = \tanh\big(\mu_\phi(s) + \sigma_\phi(s) \odot \epsilon\big)\)，\(\epsilon \sim \mathcal{N}(0, I)\)。
- **双 Q 网络与软贝尔曼目标**：同样采用双 Critic 取最小值抑制高估，并在软 TD 目标中扣除动作对数概率（即加上策略熵项）：\(y = r + \gamma \big(\min_{j=1,2} Q_{\phi'_j}(s', a') - \alpha \log \pi_\phi(a' \mid s')\big)\)。
- **温度系数 \(\alpha\) 自动调节**：将最大熵目标表述为带最小熵约束的优化问题，通过梯度下降自动调整温度系数 \(\alpha\)，使策略平均熵稳定在预设目标熵 \(\bar{\mathcal{H}}\) 附近，省去繁琐的人工调参。

## 离线强化学习（Offline RL）

在医疗、工业控制或自动驾驶等高风险领域，训练期间往往无法直接与真实环境在线试错，只能依赖一份事先采集好的静态数据集 \(\mathcal{D}\) 进行学习，这就是**离线强化学习（Offline RL）**。

离线学习最大的难题在于**分布偏移（Distribution Shift）导致的分布外动作（OOD Actions）高估**：当策略尝试给出数据集中从未出现过的动作 \(a_{\text{ood}}\) 时，Q 网络对该动作缺乏样本监督，可能给出虚高的预测值；策略随之进一步偏向这些 OOD 动作，且误差会通过自举不断放大，最终导致策略崩溃。以下三个经典算法分别从动作空间约束、策略正则化和保守价值估计三个角度应对这一问题。

### BCQ（Batch-Constrained Deep Q-learning）

Fujimoto 等人在 2019 年提出 **BCQ**，核心思路是**从源头上限制策略只能生成与数据集分布相近的动作**。BCQ 用一个条件变分自编码器（CVAE）拟合数据集中状态下的常见动作分布，采样出候选动作 \(a_{\text{safe}}\)，再由一个幅度受限的微调网络 \(\xi_\phi(s, a_{\text{safe}}) \in [-\Phi, \Phi]\) 对其做小范围扰动，在生成的候选动作集合中挑选 Q 值最高者，避免查询远离数据支撑集的 OOD 动作。

### BRAC（Behavior Regularized Actor-Critic）

Google Research 在 2019 年系统梳理了**行为正则化**框架 **BRAC**，通过在优化目标中显式惩罚当前策略 \(\pi\) 与数据采集行为策略 \(\pi_b\) 之间的散度（如 KL 散度或 MMD）来约束偏移：

- **BRAC-p（策略正则）**：在 Actor 更新目标中减去散度惩罚项：\(\mathbb{E}_{s \sim \mathcal{D}} \big[ Q(s, a) - \alpha D(\pi(\cdot \mid s), \pi_b(\cdot \mid s)) \big]\)。
- **BRAC-v（价值正则）**：在 Critic 更新目标中直接加入惩罚，压低策略在分布外动作上的价值估计。

### CQL（Conservative Q-Learning）

UC Berkeley 在 2020 年提出的 **CQL** 则无需显式估计行为策略 \(\pi_b\)，而是直接在 Critic 的损失函数中加入正则项，学习一个**保守（悲观）的价值函数下界**：

$$
L_Q(\theta) = L_{\mathrm{TD}}(\theta) + \lambda\, \mathbb{E}_{s \sim \mathcal{D}} \left[ \log \sum_{a'} \exp\big(Q_\theta(s, a')\big) - \mathbb{E}_{a \sim \pi_b(\cdot \mid s)} \big[Q_\theta(s, a)\big] \right]
$$

其中第一项 \(\log \sum_{a'} \exp(Q_\theta(s, a'))\)（软最大值 LogSumExp）会统一压低当前策略覆盖到的所有动作的 Q 值（尤其是高估的 OOD 动作），而第二项 \(-\mathbb{E}_{a \sim \pi_b}[Q_\theta(s, a)]\) 则抬高数据集中真实出现过的动作的 Q 值。两者博弈之下，只有数据集支撑集内的动作能保持合理的价值，OOD 动作的虚高估值被有效抑制。

## 基于模型的强化学习（Model-Based RL）

无模型（Model-Free）方法直接从交互经验中学习价值或策略，样本效率往往较低；**基于模型的强化学习（MBRL）**则显式学习环境的**动力学模型（Dynamics Model）** \(\hat{P}_\theta(s' \mid s, a)\) 和奖励模型 \(\hat{R}_\theta(s, a)\)，从而在内部模型中进行推演规划或生成模拟数据，减少真实环境交互次数。

对于确定性环境，转移模型可用神经网络做回归预测；对于随机性环境，连续空间常使用**高斯混合模型（GMM）**或高斯分布网络输出下一状态的均值与方差，通过最大化真实转移的负对数似然进行训练。MBRL 的核心难点在于**模型误差累积（Compounding Model Error）**——模型在未探索区域存在预测偏差，若在模型里向后推演步数过长，微小偏差会迅速滚雪球般放大。

### Dyna 架构

Sutton 在 1990 年提出的 **Dyna 架构**将真实交互学习与内部模型规划统一起来：智能体每与真实环境交互一步，一方面用真实转移直接更新价值/策略网络，另一方面更新学到的环境模型；随后在两次真实交互之间，从历史状态中采样并利用环境模型生成多条模拟转移（Planning Steps）反复更新策略，从而成倍提升样本利用率。

### PETS

Chua 等人在 2018 年提出的 **PETS** 重点刻画了动力学模型的不确定性。PETS 独立训练由 \(B\) 个概率神经网络组成的**概率模型系综（Probabilistic Ensembles）**，借此将预测总方差拆解为两类不确定性：

$$
\underbrace{\frac{1}{B} \sum_{i=1}^B \sigma_i^2(s, a)}_{\text{偶然不确定性 (Aleatoric)}} + \underbrace{\frac{1}{B} \sum_{i=1}^B \big(\mu_i(s, a) - \bar{\mu}(s, a)\big)^2}_{\text{认知不确定性 (Epistemic)}}
$$

- **偶然不确定性**：反映环境本身固有的随机噪声，由单个模型的预测方差衡量；
- **认知不确定性**：反映模型因训练数据不足导致的认知盲区，由系综内不同模型预测均值之间的分歧度衡量。

决策时，PETS 结合轨迹采样与**模型预测控制（MPC，采用交叉熵方法 CEM 求解）**进行在线滚动规划，只执行规划序列的第一步动作，有效抑制单次长程规划误差。

### MBPO（Model-Based Policy Optimization）

Janner 等人在 2019 年提出的 **MBPO** 证明了：**与其在学得的环境模型里跑整条长轨迹，不如从真实状态出发只做短视界推演（Short Rollouts，如 \(H \in [1, 15]\) 步）**。通过严格限制模型推演步长，MBPO 将模型累积误差控制在理论可控范围内，再将生成的短步模拟转移与真实交互数据按比例混合，交给 **SAC** 等无模型算法进行高效更新，在连续控制基准上实现了极高的样本效率。

## 蒙特卡洛树搜索与棋类规划

**蒙特卡洛树搜索（Monte Carlo Tree Search, MCTS）**在给定当前状态与环境模型的前提下，通过反复构建和扩展非对称搜索树来评估动作价值。单次 MCTS 迭代包含四个阶段：

1. **选择（Selection）**：从根节点出发，沿树策略向下遍历直至遇到未完全扩展的节点。经典树策略 **UCT** 将多臂老虎机的 UCB1 公式引入树搜索，兼顾历史胜率与探索：

   $$
   a_t = \arg\max_a \left[ \frac{w_i}{n_i} + c \sqrt{\frac{\ln N}{n_i + 1}} \right]
   $$

   其中 \(w_i / n_i\) 为第 \(i\) 个子节点的平均价值（利用项），\(N\) 为父节点总访问次数，\(n_i\) 为该子节点访问次数，\(c\) 为探索常数。
2. **扩展（Expansion）**：若当前节点非终止状态且仍有未尝试动作，则展开其中一个动作并生成对应的子节点。
3. **模拟（Simulation / Rollout）**：从新扩展的节点出发，按默认快速走子策略推进至终局或最大深度，获取结果回报 \(G\)。
4. **反向传播（Backpropagation）**：将回报 \(G\) 沿搜索路径逐层回传至根节点，更新沿途所有节点的访问次数 \(N(s, a)\) 与平均价值估计 \(Q(s, a)\)。

搜索预算耗尽后，根节点按访问次数分布 \(\pi_{\mathrm{MCTS}}(a) \propto N(s, a)^{1/\tau}\) 输出动作策略（\(\tau\) 为温度参数，控制决策的探索程度）。

### AlphaZero

早期 AlphaGo 仍依赖人类专家棋谱做监督预训练；DeepMind 在 2017 年提出的 **AlphaZero** 则完全摒弃人类知识，仅凭已知游戏规则与**自我博弈（Self-Play）**从零训练。

AlphaZero 用一个双头深度残差网络 \(f_\theta(s) = (\mathbf{p}, v)\) 改造了传统 MCTS：

- **PUCT 选择公式**：在 UCT 的探索项中引入神经网络预测的先验概率 \(P(a \mid s)\)，引导搜索树优先探索更有前景的分支：

  $$
  A(s) = \arg\max_a \left[ Q(s, a) + c_{\mathrm{puct}}\, P(a \mid s)\, \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]
  $$

- **价值网络替代随机 Rollout**：到达叶节点时不再运行高方差的随机走子模拟，而是直接用神经网络输出的标量价值 \(v\) 作为该叶节点的评估值进行反向传播。
- **自博弈训练闭环**：对弈中每步用 MCTS 搜索得到比当前网络更强的策略 \(\pi_{\mathrm{MCTS}}\) 并据此落子；整局结束得到胜负结果 \(z \in \{-1, 0, +1\}\) 后，通过联合损失 \(L(\theta) = (z - v)^2 - \boldsymbol{\pi}_{\mathrm{MCTS}}^\top \log \mathbf{p}_\theta + c\|\theta\|^2\) 同步训练价值头与策略头，实现网络能力与搜索质量的螺旋上升。

### MuZero

AlphaZero 仍需要事先提供精确的游戏规则（完美动力学模型）。DeepMind 在 2020 年提出的 **MuZero** 进一步去除了这一前提：它用神经网络在**潜在空间（Latent Space）**中学习一套专为规划服务的隐式模型——由**表示网络**将观测编码为初始隐状态，由**动力学网络**预测下一隐状态与即时奖励，由**预测网络**输出策略与价值——随后直接在隐空间中运行 MCTS，在未知规则的 Atari 游戏与棋类任务上均达到了顶尖水平。

## RL 与模型预测控制结合（RL-MPC）

### POLO（Plan Online, Learn Offline）

Lowrey 等人在 2019 年提出的 **POLO** 将在线模型预测控制（MPC）与离线学习到的价值函数结合起来，在 \(H\) 步有限视界内做局部动力学规划，而在第 \(H\) 步末端接上全局价值估计作为**终端价值（Terminal Value）**：

$$
Q_t^H(s_t, a_t) = \mathbb{E} \left[ \sum_{k=0}^{H-1} \gamma^k r_{t+k+1} + \gamma^H V_{\text{target}}(s_{t+H}) \,\middle|\, s_t, a_t \right]
$$

这一形式统一了纯无模型 RL 与纯 MPC：当 \(H = 1\) 时退化为单步自举的 Model-Free RL；当 \(H \to \infty\) 时退化为完全依赖模型长程推演的 MPC；而取适中的 \(1 < H < \infty\) 时，既能利用 MPC 精准处理短期动力学与安全约束，又能依靠 RL 学到的 \(V\) 函数弥补 MPC 视野受限的短板。

## 元强化学习（Meta-RL）

传统强化学习通常针对单一固定任务从零训练，一旦环境动力学或奖励目标稍作改变就需重新训练。**元强化学习（Meta-RL）**通过在同分布的任务族 \(P(\mathcal{M})\) 上进行元训练，让智能体「学会如何快速学习」，在面对新任务时仅需极少交互回合即可迅速适应。

### \(\mathrm{RL}^2\) {#rl2}

Duan 等人在 2016 年提出的 **\(\mathrm{RL}^2\)** 将整个强化学习探索与适应过程隐式编码进循环神经网络（LSTM / GRU）的隐藏状态中。训练时，智能体在同一个任务上连续运行多个回合组成一个 Trial，期间每步将 \((s_t, a_{t-1}, r_{t-1}, d_{t-1})\) 一并输入 RNN，且**跨回合保留 RNN 隐藏状态不重置**。外层则用常规策略梯度算法（如 TRPO/PPO）最大化整个 Trial 的总折扣回报，从而把 RNN 训练成一个内嵌试错与记忆能力的快速自适应控制器。

### MAML 与 Reptile

- **MAML（Model-Agnostic Meta-Learning，2017）**：旨在学习一组对新任务变化高度敏感的**最佳模型初始参数 \(\theta\)**。在每个采样任务上，先用 \(\theta\) 采集轨迹并做 \(K\) 步内层梯度更新得到任务专属参数 \(\theta_{\text{fast}}\)，再在 \(\theta_{\text{fast}}\) 上评估验证损失并沿计算图反向求导更新初始参数 \(\theta\)（涉及二阶海瑟矩阵计算），使模型从 \(\theta\) 出发只需几步微调就能取得优异表现。
- **Reptile（2018）**：对 MAML 做了简洁的一阶近似——无需计算昂贵的二阶导数，只需在多个采样任务上分别做 \(K\) 步随机梯度更新得到 \(\theta_{\text{fast}}^{(i)}\)，然后直接将初始参数 \(\theta\) 朝各任务微调后参数的平均方向移动：\(\theta \leftarrow \theta + \beta \frac{1}{N} \sum_i (\theta_{\text{fast}}^{(i)} - \theta)\)，实现简单且运行高效。

## 逆强化学习（Inverse RL, IRL）

在许多实际场景中，人工编写精确、无漏洞的奖励函数往往比收集专家示范轨迹更加困难。**逆强化学习（IRL）**反其道而行之：给定专家示范轨迹，反推出能够解释专家最优行为的潜在奖励函数 \(R(s, a)\)。

IRL 面临的核心难点是**奖励函数的非唯一性（Ill-posedness）**：同一套专家行为往往可以由无数个不同的奖励函数（例如全零奖励）导出。

### MaxEnt IRL（最大熵逆强化学习）

Ziebart 等人在 2008 年提出 **MaxEnt IRL**，引入信息论中的**最大熵原理**消除奖励歧义：在所有能够匹配专家轨迹统计特征期望的策略分布中，选择**香农熵最大**的分布（即在匹配特征的前提下不作额外人为假设，允许专家存在轻微的随机次优波动）。在该假设下，轨迹服从玻尔兹曼分布 \(P(\tau \mid \theta) = \frac{1}{Z(\theta)} \exp\big(R_\theta(\tau)\big)\)，奖励参数 \(\theta\) 的对数似然梯度恰好等于专家与当前策略的特征期望之差：

$$
\nabla_\theta L(\theta) = \hat{\mu}(\pi_E) - \hat{\mu}(\pi_\theta)
$$

通过交替执行「在当前 \(R_\theta\) 下求解最大熵策略」与「沿特征期望差更新 \(\theta\)」，即可逐步恢复奖励函数。

### GAIL 与 AIRL

MaxEnt IRL 每次外层更新都需在内层完整求解一次 RL 问题，计算开销极大。Ho 和 Ermon 在 2016 年提出的 **GAIL（Generative Adversarial Imitation Learning）**指出，模仿学习本质上等价于在状态-动作占用测度空间中缩小策略与专家之间的距离，从而引入 **GAN** 框架：训练一个判别器 \(D_\omega(s, a)\) 区分状态-动作对来自专家还是策略，同时用 \(r(s, a) = -\log\big(1 - D_\omega(s, a)\big)\) 作为代理奖励，驱动策略网络（生成器，常用 PPO 更新）去「欺骗」判别器。

由于 GAIL 学到的判别器输出依赖于当前策略，无法直接作为可迁移的独立奖励函数，Fu 等人在 2017 年进一步提出 **AIRL（Adversarial Inverse Reinforcement Learning）**，将判别器设计为解耦的结构化形式：

$$
D_{\theta, \phi}(s, a, s') = \frac{\exp\big(f_{\theta, \phi}(s, a, s')\big)}{\exp\big(f_{\theta, \phi}(s, a, s')\big) + \pi(a \mid s)}, \quad f_{\theta, \phi}(s, a, s') = g_\theta(s, a) + \gamma h_\phi(s') - h_\phi(s)
$$

其中 \(g_\theta(s, a)\) 专门恢复状态-动作奖励函数，\(h_\phi(s)\) 吸收环境动力学相关的价值塑形项。对抗训练收敛后，即可直接提取出具有跨环境迁移能力的奖励网络 \(g_\theta(s, a)\)。

## 安全强化学习（Safe RL）

在真实物理控制中，仅仅追求高回报远远不够，还必须保证智能体不触发碰撞、过载等危险状态。安全强化学习通常建立在**约束马尔可夫决策过程（CMDP）**之上：在标准 MDP 之外额外定义成本函数 \(C(s, a)\) 与允许的累计成本上限 \(d\)，要求在最大化期望回报的同时满足期望累计成本约束：

$$
\max_\pi \; J_R(\pi) = \mathbb{E}_\pi \left[ \sum_{t=0}^{\infty} \gamma^t r_t \right] \quad \text{s.t.} \quad J_C(\pi) = \mathbb{E}_\pi \left[ \sum_{t=0}^{\infty} \gamma^t c_t \right] \le d
$$

### CPO（Constrained Policy Optimization）

Achiam 等人在 2017 年提出的 **CPO** 将 TRPO 扩展到 CMDP，在局部信赖域内同时对奖励目标和成本约束做泰勒近似，求解带双约束的局部优化问题：

$$
\begin{aligned}
\max_{\Delta \theta} \quad & g^\top \Delta \theta \\
\text{s.t.} \quad & \frac{1}{2} \Delta \theta^\top F \Delta \theta \le \delta \\
& b + c^\top \Delta \theta \le 0
\end{aligned}
$$

其中 \(g = \nabla J_R(\theta)\) 为奖励梯度，\(c = \nabla J_C(\theta)\) 为成本梯度，\(b = J_C(\theta) - d\) 为当前成本超出阈值的余量。当约束未激活时退化为标准 TRPO；当约束活跃时解析求出兼顾奖励提升与成本控制的更新步长；若当前策略已严重违规导致无可行解，则执行纯成本下降恢复步，从理论上保障每次更新满足安全约束。

### PPO-Lagrangian

**PPO-Lagrangian** 采用拉格朗日对偶方法，将带约束问题转化为无约束的极大极小鞍点问题：

$$
\max_\pi \min_{\lambda \ge 0} \; \mathbb{E}_\pi \left[ \sum_{t=0}^{\infty} \gamma^t \big(r_t - \lambda (c_t - d)\big) \right]
$$

训练时交替进行两步：先固定惩罚系数 \(\lambda\)，用构造的复合奖励 \(r_t - \lambda c_t\) 运行标准 PPO 更新策略；再固定策略评估当前平均成本 \(J_C(\pi)\)，沿 \(\lambda \leftarrow \max\big(0, \lambda + \eta (J_C(\pi) - d)\big)\) 更新乘子——成本超标时自动加大惩罚权重，成本安全时则放宽限制。

### LAC（Lyapunov-based Actor-Critic）

Han 等人在 2020 年提出的 **LAC** 借鉴控制理论中的**李雅普诺夫稳定性（Lyapunov Stability）**，将安全约束转化为状态级的稳定性条件。通过训练一个安全 Critic 网络 \(L_\psi(s, a)\) 拟合累计约束成本，并要求其在状态转移过程中满足期望严格递减条件：

$$
\mathbb{E}_{s' \sim P,\, a' \sim \pi} \big[L_\psi(s', a')\big] - L_\psi(s, a) \le -\alpha_3 c(s, a)
$$

随后通过拉格朗日乘子将该李雅普诺夫下降条件融入策略更新目标，引导系统状态渐近收敛至安全平衡区域。

## 参考文献

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*. [提出 DQN，引入经验回放与目标网络]
- Bellemare, M. G., Dabney, W., & Munos, R. (2017). A Distributional Perspective on Reinforcement Learning (C51). *ICML*. [提出分布式价值学习，预测回报分布]
- Hessel, M., et al. (2018). Rainbow: Combining Improvements in Deep Reinforcement Learning. *AAAI*. [整合 DQN 的六项核心改进]
- Badia, A. P., et al. (2020). Agent57: Outperforming the human baseline on Atari 57 games. *ICML*. [结合内在好奇心与 UCB 元控制器，在全部 57 款 Atari 游戏超越人类基线]
- Schulman, J., et al. (2015). Trust Region Policy Optimization (TRPO). *ICML*. [基于 KL 约束的信赖域策略优化]
- Mnih, V., et al. (2016). Asynchronous Methods for Deep RL (A3C). *ICML*. [异步并行优势 Actor-Critic 框架]
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms (PPO). *arXiv*. [用裁剪替代目标近似信赖域，兼顾简洁与稳定]
- Wu, Y., et al. (2017). Scalable trust-region method for deep reinforcement learning using Kronecker-factored approximation (ACKTR). *NeurIPS*. [用 K-FAC 近似自然梯度加速 Actor-Critic]
- Haarnoja, T., et al. (2018). Soft Actor-Critic (SAC). *ICML*. [最大熵框架下的异策略随机 Actor-Critic]
- Lillicrap, T. P., et al. (2015). Continuous control with deep reinforcement learning (DDPG). *arXiv*. [将确定性策略梯度与经验回放、目标网络结合]
- Fujimoto, S., van Hoof, H., & Meger, D. (2018). Addressing Function Approximation Error in Actor-Critic Methods (TD3). *ICML*. [提出双 Q 网络、延迟策略更新与目标策略平滑]
- Fujimoto, S., Meger, D., & Precup, D. (2019). Off-Policy Deep Reinforcement Learning without Exploration (BCQ). *ICML*. [约束动作在数据支撑集内，开启现代离线 RL 研究]
- Wu, Y., Tucker, G., & Nachum, O. (2019). Behavior Regularized Offline Reinforcement Learning (BRAC). *NeurIPS*. [系统分析行为策略正则化在离线 RL 中的作用]
- Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). Conservative Q-Learning for Offline Reinforcement Learning (CQL). *NeurIPS*. [通过保守 Q 值下界约束抑制分布外动作高估]
- Sutton, R. S. (1990). Integrated Architectures for Learning, Planning, and Reacting (Dyna). *AAAI*. [统一直接学习与基于模型的规划]
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). Deep Reinforcement Learning in a Probabilistic Model (PETS). *NeurIPS*. [概率模型系综与 MPC 结合，显式刻画不确定性]
- Janner, M., Fu, J., Zhang, M., & Levine, S. (2019). When to Trust Your Model: Model-Based Policy Optimization (MBPO). *NeurIPS*. [短视界模型推演配合 SAC 更新，降低模型误差累积]
- Lowrey, K., et al. (2019). Plan Online, Learn Offline: Efficient Learning and Exploration via Model-Based Control (POLO). *ICLR*. [将 MPC 在线规划与 RL 终端价值函数结合]
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero). *Science*. [纯自博弈结合深度网络与 MCTS]
- Schrittwieser, J., et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model (MuZero). *Nature*. [在未知规则下学习隐空间动力学模型并结合 MCTS 规划]
- Duan, Y., et al. (2016). \(\mathrm{RL}^2\): Fast Reinforcement Learning via Slow Reinforcement Learning. *arXiv*. [用循环网络隐藏状态实现跨回合快速自适应]
- Finn, C., Abbeel, P., & Levine, S. (2017). Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (MAML). *ICML*. [学习可快速微调的模型初始参数]
- Nichol, A., Achiam, J., & Schulman, J. (2018). On First-Order Meta-Learning Algorithms (Reptile). *arXiv*. [MAML 的高效一阶近似算法]
- Ziebart, B. D., et al. (2008). Maximum Entropy Inverse Reinforcement Learning. *AAAI*. [引入最大熵原理解决逆强化学习奖励非唯一性]
- Ho, J., & Ermon, S. (2016). Generative Adversarial Imitation Learning (GAIL). *NeurIPS*. [将模仿学习表述为占用测度空间的对抗分布匹配]
- Fu, J., Luo, K., & Levine, S. (2017). Learning Robust Rewards with Adversarial Inverse Reinforcement Learning (AIRL). *ICLR*. [结构化判别器恢复可迁移的奖励函数]
- Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017). Constrained Policy Optimization (CPO). *ICML*. [带安全成本约束的信赖域策略优化]
- Ray, A., Achiam, J., & Amodei, D. (2019). Benchmarking Safe Exploration in Deep Reinforcement Learning. *arXiv*. [提出 Safety Gym 基准与 PPO-Lagrangian 等安全基线]
- Han, M., Zhang, L., Wang, J., & Pan, W. (2020). Actor-Critic Reinforcement Learning for Control with Stability Guarantee (LAC). *IEEE Robotics and Automation Letters*. [基于李雅普诺夫稳定性的安全 Actor-Critic]

# 强化学习的几个延伸方向

## 按问题视角看算法

前面按价值学习、策略梯度与系统建模划分算法，是为了把更新机制理清楚。下面换一个角度，从具体工程问题切入：只有固定离线数据时如何稳妥提取策略，面对硬性安全成本如何一阶求解，面对高维视觉输入如何压缩状态空间，以及大模型与量子计算如何与决策过程交叉。

## 离线强化学习的新范式

### IQL（Implicit Q-Learning）

Kostrikov 等人在 2021 年提出的 **IQL** 旨在解决一个核心痛点：**如何在完全不查询数据集外动作（OOD Actions）的前提下，从离线数据中提取出最优策略**。IQL 利用非对称的 **Expectile 回归**估计状态价值 \(V_\psi(s)\)，再用优势加权行为克隆提取策略，全程无需显式估计行为策略。

- **Expectile 回归**：对正残差和负残差赋予不同的平方损失权重：

  $$
  L_\tau(u) = \big|\tau - \mathbb{I}(u < 0)\big| \cdot u^2, \quad u = y_{\text{target}} - y_{\text{pred}}
  $$

  当 \(\tau = 0.5\) 时退化为普通均方误差（估计条件均值）；当 \(\tau > 0.5\)（如 \(\tau = 0.7\) 或 \(0.9\)）时，算法重罚低估、宽容高估，从而把 \(V_\psi(s)\) 拉向数据集中同类状态下表现最好的那批动作的价值，起到近似 \(\max\) 算子的效果。
- **隐式贝尔曼更新**：先用 Expectile 回归训练状态价值网络 \(J_V(\psi) = \mathbb{E}_{(s,a) \sim \mathcal{D}} \big[ L_\tau\big(Q_\theta(s, a) - V_\psi(s)\big) \big]\)；随后在更新 Q 网络时，直接用 \(V_\psi(s')\) 替代 \(\max_{a'} Q(s', a')\)：

  $$
  J_Q(\theta) = \mathbb{E}_{(s, a, s') \sim \mathcal{D}} \Big[ \big( Q_\theta(s, a) - (r(s, a) + \gamma V_\psi(s')) \big)^2 \Big]
  $$

  全程只对数据集中真实存在的 \((s, a)\) 求值，彻底规避了 OOD 查询。
- **优势加权行为克隆（AWR）提取策略**：价值网络收敛后，用指数优势作为权重拟合数据集中动作的对数似然：

  $$
  J_\pi(\phi) = \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \exp\big(\beta (Q_\theta(s, a) - V_\psi(s))\big) \log \pi_\phi(a \mid s) \Big]
  $$

### Decision Transformer（DT）

Chen 等人在 2021 年提出的 **Decision Transformer** 将离线强化学习重塑为一个**条件序列建模（Conditional Sequence Modeling）**问题，绕开了贝尔曼自举与价值估计。

DT 用从当前时刻到回合结束的**未来累计回报（Returns-to-Go, RTG）** \(\hat{R}_t = \sum_{k=t}^T r_k\) 作为条件信号，将整条轨迹整理为自回归序列：

$$
\tau = \big(\hat{R}_1, s_1, a_1,\; \hat{R}_2, s_2, a_2,\; \dots,\; \hat{R}_T, s_T, a_T\big)
$$

训练时，Causal Transformer 接收历史片段与当前 \((\hat{R}_t, s_t)\)，直接通过监督学习（连续动作用 MSE，离散动作用交叉熵）预测当时实际执行的动作 \(a_t\)。推理执行时，只需在初始时刻输入期望的目标总回报（如专家水平 \(\hat{R}_1\)），每执行一步便从目标中扣除刚获得的即时奖励 \(\hat{R}_{t+1} = \hat{R}_t - r_t\)，即可自回归地生成后续动作序列。

## 一阶安全强化学习

### FOCOPS（First-Order Constrained Optimization in Policy Space）

CPO 需要求解二阶海瑟矩阵近似，计算开销大。Zhang 等人在 2020 年提出的 **FOCOPS** 分为两步求解安全约束问题：先在无参数化的非参数策略空间中解析求出满足成本约束的最优局部目标策略 \(\pi^*\)，再通过监督学习（最小化策略间的 KL 散度）将其投影回神经网络参数空间。

在实现上，FOCOPS 同时训练奖励 Critic 和成本 Critic 分别估计回报优势 \(A_r\) 与成本优势 \(A_c\)，结合拉格朗日乘子 \(\lambda\) 构造复合优势 \(A_{\text{total}} = A_r - \lambda A_c\)，通过一阶梯度更新即可兼顾稳定性与约束满足率。

## 潜在空间世界模型

### Dreamer 系列

直接在高维图像像素空间预测未来画面不仅计算昂贵，还容易在无关背景纹理上浪费模型容量。Hafner 等人提出的 **Dreamer** 系列通过**循环状态空间模型（RSSM）**将高维视觉观测压缩进紧凑的潜在状态（Latent State）空间，在隐空间内推演未来轨迹（「做梦」）并训练 Actor-Critic：

- **DreamerV1（2019）**：提出 RSSM，将确定性循环记忆路径与随机潜在变量结合，在低维隐空间内开展想象轨迹推演与梯度反向传播优化策略，大幅提升视觉控制任务的样本效率。
- **DreamerV2（2020）**：发现相比连续高斯潜变量，采用**离散分类分布（Categorical Latent Variables）**配合直通梯度估计（Straight-Through Gradients）能更准确地刻画环境中的离散跳变与多模态状态，成为首个在 Atari 基准上击败人类的纯基于模型算法。
- **DreamerV3（2023）**：引入 **Symlog 变换**（\(\mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)\)）等归一化机制，抹平了不同任务间奖励与观测数值量级的巨大差异，实现了用**同一套固定超参数**跨领域通用求解（从连续控制到在《我的世界》中从零挖掘钻石）。

## 前沿交叉方向

### 大语言模型与强化学习（LLM & RL）

大模型与强化学习的结合目前主要沿三条路线展开：

- **RLHF / RLAIF（用 RL 对齐大模型）**：预训练让语言模型学会了续写文本，但尚未对齐人类的有用性与安全性偏好。以 PPO 及后续的 GRPO 等算法为代表，利用人类偏好训练的奖励模型或规则验证器提供奖励信号，对大模型进行策略微调。
- **VLA（视觉-语言-动作大模型）**：以 RT-2、Octo、OpenVLA 为代表，直接用大规模互联网图文与机器人多模态轨迹微调预训练多模态大模型，使其直接理解自然语言指令与视觉输入并输出底层机器人控制动作，赋予具身智能体跨任务的语义泛化能力。
- **LLM4RL（大模型辅助 RL 管线）**：将大模型作为高层推理大脑辅助传统强化学习——例如 **Eureka** 利用 LLM 自动编写并迭代优化复杂任务的奖励函数代码；**SayCan** 由 LLM 拆解高层语义子目标，交由底层 RL 技能库执行；**Reflexion** 则让 LLM 复盘失败轨迹日志生成语言反思，指导下一轮决策改进。

### 量子强化学习（QRL）

量子强化学习探讨如何将量子计算引入探索与决策过程，但阅读相关文献时需注意区分理论假设边界：

- **量子叠加与搜索加速**：在允许对环境或模型进行相干量子查询（Quantum Oracle Access）的理想设定下，可利用振幅放大（如 Grover 搜索）在动作选择或状态搜索上实现二次加速；但这依赖特定的量子查询接口，不能直接推导出任意经典物理交互环境都能获得指数或二次试错加速。
- **量子纠缠与多智能体协作**：纠缠态可在多个智能体之间产生超越经典关联的测量相关性（例如在无需即时通信的协调博弈中提升协作上限）；但若要显式交换各自观测到的状态信息，依然受限于经典通信信道。

## 总结

从离线学习、安全约束到世界模型与跨领域交叉，各类延伸方法的差别本质上取决于**约束条件与信息来源**：仅有静态数据时重在抑制分布外高估；存在物理安全红线时重在显式管控累计成本；高维观测下重在构建紧凑且低误差的隐空间动力学模型。实际落地时，仍需根据样本获取成本、安全容忍度与计算预算权衡选型。

## 参考文献

- Kostrikov, I., Nair, A., & Levine, S. (2021). Offline Reinforcement Learning with Implicit Q-Learning (IQL). *ICLR*. [利用 Expectile 回归实现无需查询 OOD 动作的离线学习]
- Chen, L., et al. (2021). Decision Transformer: Reinforcement Learning via Sequence Modeling. *NeurIPS*. [将离线 RL 转化为按目标回报条件自回归预测动作的序列建模问题]
- Hafner, D., et al. (2019). Dream to Control: Learning Behaviors by Latent Imagination (DreamerV1). *ICLR*. [提出 RSSM 潜在世界模型与隐空间想象训练]
- Hafner, D., et al. (2020). Mastering Atari with Discrete World Models (DreamerV2). *ICLR*. [引入离散潜在变量提升复杂离散环境建模能力]
- Hafner, D., et al. (2023). Mastering Diverse Domains through World Models (DreamerV3). *arXiv*. [通过 Symlog 等标准化设计实现跨领域通用世界模型]
- Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback (InstructGPT / RLHF). *NeurIPS*. [基于人类偏好奖励模型与 PPO 微调大语言模型]
- Brohan, A., et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. *CoRL*. [将视觉-语言大模型迁移至端到端机器人控制]
- Ma, Y. J., et al. (2023). Eureka: Human-Level Reward Design via Coding Large Language Models. *ICLR*. [利用大语言模型自动生成并迭代演化 RL 奖励函数]
- Shinn, N., et al. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning. *NeurIPS*. [通过语言自我反思机制复盘改进决策策略]
- Zhang, S., Liu, Y., & Ding, Z. (2020). First-Order Constrained Optimization in Policy Space (FOCOPS). *NeurIPS*. [一阶策略空间投影求解安全约束强化学习]

# 多智能体强化学习（MARL）

## 基础理论与范式

当多个智能体在同一个环境中同时学习时，单个智能体面临的核心挑战来自两方面：一是**环境非平稳性（Non-stationarity）**——你刚适应当前环境，队友或对手的策略也同步更新了，导致状态转移规律不断漂移；二是**部分可观测性（Partial Observability）**——每个智能体往往只能看到局部视野，无法掌握全局态势。

### 马尔可夫博弈（Markov Games）

作为单智能体 MDP 的多智能体自然推广，马尔可夫博弈定义为一个元组 \(\big(\mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{N}}, P, \{R_i\}_{i \in \mathcal{N}}, \gamma\big)\)：

- **智能体集合**：\(\mathcal{N} = \{1, 2, \dots, N\}\)；
- **全局状态空间**：\(\mathcal{S}\)；
- **联合动作空间**：每个智能体 \(i\) 拥有局部动作空间 \(\mathcal{A}_i\)，联合动作为 \(\mathbf{a} = (a_1, \dots, a_N) \in \mathcal{A} = \prod_{i=1}^N \mathcal{A}_i\)；
- **状态转移函数**：\(P(s' \mid s, \mathbf{a})\)，环境演变由所有智能体的联合动作共同决定；
- **奖励函数**：\(R_i(s, \mathbf{a}, s')\) 为智能体 \(i\) 获得的即时奖励（纯合作任务中通常共享全局奖励 \(R_1 = \dots = R_N\)）。

智能体 \(i\) 的目标是最大化自身期望折扣累计回报：

$$
J_i(\pi_i, \boldsymbol{\pi}_{-i}) = \mathbb{E}_{\mathbf{a} \sim \boldsymbol{\pi},\, s \sim P} \left[ \sum_{t=0}^{\infty} \gamma^t R_i(s_t, \mathbf{a}_t, s_{t+1}) \right]
$$

由于 \(J_i\) 显式依赖其他所有智能体的联合策略 \(\boldsymbol{\pi}_{-i}\)，单个智能体的最优策略不再是静态的，而是随他人策略变化的**最佳响应（Best Response）**。因此，多智能体博弈的求解目标通常是寻找某种**均衡（Equilibrium）**（如纳什均衡、相关均衡、斯塔克伯格均衡）或合作下的帕累托最优。

### 部分可观测性与 Dec-POMDP

在团队协作任务（如多机协同或《星际争霸》微操）中，每个智能体只能获取局部观测 \(o_i = \Omega(s, i) \in \mathcal{O}_i\)，并维护各自的动作-观测历史 \(\tau_i\)。这类共享团队奖励的合作任务通常建模为**分散式部分可观测马尔可夫决策过程（Dec-POMDP）**。

### 三种训练与执行架构

根据训练期与执行期信息共享程度的不同，MARL 分为三种经典架构：

- **完全集中式（Centralized Training & Execution）**：将所有智能体合并为一个「超级智能体」，输入全局状态 \(s\) 并输出联合动作 \(\mathbf{a}\)。虽然消除了非平稳性，但联合动作空间随智能体数量呈指数级爆炸，且实际部署时需要无延迟的全局实时通信，扩展性差。
- **完全分布式 / 独立学习（Independent Learning）**：每个智能体独立运行单智能体算法（如 IQL、IPPO），把其他智能体一律视为环境的一部分。实现简单、扩展性强，但从个体视角看环境高度非平稳，经验回放极易失效，难以稳定收敛。
- **集中训练分散执行（CTDE, Centralized Training with Decentralized Execution）**：当前合作式 MARL 的主流范式（如 QMIX、MADDPG、MAPPO）。**训练阶段**允许 Critic 或混合网络访问全局状态 \(s\) 与队友动作等全局信息，以稳定价值评估与信用分配；**执行阶段**每个智能体的 Actor 仅依赖自身的局部观测历史 \(\tau_i\) 独立决策，兼顾了训练稳定性与部署灵活性。

### 主要算法路线

- **基于价值分解（Value Decomposition）**：主要面向纯合作任务，将团队全局联合动作价值 \(Q_{\mathrm{jt}}(s, \mathbf{a})\) 分解为各智能体的局部个体价值 \(Q_i(\tau_i, a_i)\)，解决多智能体信用分配难题。
- **基于多智能体策略梯度（MAPG）**：将 Actor-Critic 架构扩展至 CTDE（如 MADDPG、COMA、MAPPO），利用集中式 Critic 评估局部 Actor 的策略梯度。
- **基于通信与交互（Communication）**：允许智能体在执行期通过学习到的显式消息传递机制交换信息，弥补局部视野受限。

## 经典算法脉络

在 CTDE 价值分解方法中，训练期评估的是团队联合价值 \(Q_{\mathrm{jt}}(s, \mathbf{a})\)，而执行期各智能体只能根据自己的局部价值 \(Q_i(\tau_i, a_i)\) 独立贪心选动作。为保证执行时的局部最优选择拼起来恰好等于团队的全局最优联合动作，算法必须满足 **IGM（Individual-Global-Max）原则**：

$$
\arg\max_{\mathbf{a}} Q_{\mathrm{jt}}(s, \mathbf{a}) = \Big( \arg\max_{a_1} Q_1(\tau_1, a_1),\, \dots,\, \arg\max_{a_N} Q_N(\tau_N, a_N) \Big)
$$

VDN、QMIX 和 QTRAN 等算法的演进，本质上就是在**保持 IGM 一致性的前提下，不断拓宽联合价值函数的表达能力**。

### VDN（Value-Decomposition Networks）

Sunehag 等人在 2017 年提出的 **VDN** 采用最直接的**加性分解（Additive Decomposition）**假设，将团队联合 Q 值定义为所有智能体局部 Q 值的简单求和：

$$
Q_{\mathrm{jt}}(s, \mathbf{a}) = \sum_{i=1}^{N} Q_i(\tau_i, a_i)
$$

训练时利用团队全局奖励计算全局 TD 损失 \(\mathcal{L}(\theta) = \mathbb{E}\big[\big(r + \gamma \max_{\mathbf{a}'} Q_{\mathrm{jt}}(s', \mathbf{a}'; \theta^-) - Q_{\mathrm{jt}}(s, \mathbf{a}; \theta)\big)^2\big]\)，梯度通过求和节点直接反向传播至各个体 \(Q_i\) 网络。线性求和显然满足 IGM 充分条件，但其假设全局价值仅为个体价值的线性叠加，无法刻画智能体之间复杂的非线性协同关系，且未利用训练期的全局状态 \(s\)。

### QMIX

Rashid 等人在 2018 年提出的 **QMIX** 在保证 IGM 的同时引入了全局状态信息与非线性混合能力：

- **单调混合网络（Mixing Network）**：用一个前馈神经网络将各智能体的局部输出 \(Q_1, \dots, Q_N\) 融合为全局标量 \(Q_{\mathrm{jt}}(s, \mathbf{a})\)。
- **超网络（Hypernetworks）**：混合网络的连接权重与偏置并非固定参数，而是由独立的超网络以**全局状态 \(s\)** 为输入动态生成，从而使价值分解方式随全局态势自适应调整。
- **单调性约束保证 IGM**：为确保满足 IGM 原则，QMIX 强制要求联合价值对每个个体价值单调非减：

  $$
  \frac{\partial Q_{\mathrm{jt}}}{\partial Q_i} \ge 0, \quad \forall i \in \mathcal{N}
  $$

  实现上只需对超网络生成的混合网络权重取绝对值（强制非负）即可。这样既保留了非线性表达能力，又保证了局部贪心与全局最优的一致性。

### MADDPG

Lowe 等人在 2017 年将 DDPG 推广至多智能体环境，提出了 **MADDPG**，可同时处理连续动作以及混合合作-竞争博弈。每个智能体拥有独立的局部 Actor \(\mu_i(o_i)\)（执行期仅需局部观测）和集中式 Critic \(Q_i(s, a_1, \dots, a_N)\)（训练期输入全局状态与所有智能体的联合动作）。由于 Critic 掌握了其他智能体的动作，每个智能体在评估自身策略梯度时所面对的环境变为平稳的，有效缓解了多智能体非平稳性问题。

### COMA（Counterfactual Multi-Agent Policy Gradients）

Foerster 等人在 2018 年提出的 **COMA** 聚焦于离散合作任务中的**多智能体信用分配（Credit Assignment）**问题：当团队共同拿到一笔全局奖励时，如何判断究竟是哪位队友贡献最大、哪位队友在「搭便车」？

COMA 采用集中式 Critic 估计联合动作价值 \(Q(s, \mathbf{a})\)，并为每个智能体 \(i\) 构造**反事实基线（Counterfactual Baseline）**——固定其他队友的动作 \(\mathbf{a}_{-i}\) 不变，对智能体 \(i\) 自身所有可能动作的 Q 值按策略加权求平均，从而得出智能体 \(i\) 当前动作相对于其平均水平的边际贡献（反事实优势）：

$$
A_i(s, \mathbf{a}) = Q(s, \mathbf{a}) - \sum_{a'_i} \pi_i(a'_i \mid \tau_i)\, Q\big(s, (a'_i, \mathbf{a}_{-i})\big)
$$

由于反事实基线不依赖智能体 \(i\) 实际采样的动作 \(a_i\)，该优势函数无偏且大幅降低了多智能体策略梯度的方差。

### MAVEN（Multi-Agent Variational Exploration）

QMIX 的单调性约束在面对需要高度协同探索的任务时容易陷入次优均衡。Mahajan 等人在 2019 年提出的 **MAVEN** 引入了**分层潜变量探索机制**：在每个回合开始时采样一个离散或连续潜变量 \(z \sim P(z)\) 作为团队的「宏观协作模式指令」，并将其同时输入各智能体的局部网络 \(Q_i(\tau_i, a_i, z)\) 与混合网络。

为避免网络忽略潜变量 \(z\)，MAVEN 通过训练一个变分判别器 \(q_\phi(z \mid \tau)\) 最大化潜变量 \(z\) 与团队轨迹 \(\tau\) 之间的**互信息** \(I(z; \tau)\)，等价于为智能体提供内在奖励 \(\log q_\phi(z \mid \tau)\)，迫使不同的 \(z\) 诱导出截然不同的团队协作行为，从而实现有组织的深层协同探索。

### QTRAN

QMIX 的单调性约束虽然是 IGM 的充分条件，但并非必要条件，对于某些非单调协同博弈仍存在表达瓶颈。Son 等人在 2019 年提出的 **QTRAN** 放宽了结构限制，转而通过构造一组充分必要线性约束来直接刻画 IGM 条件：引入全局状态价值修正网络 \(V_{\mathrm{jt}}(s)\)，要求分散式个体 Q 值之和 \(\sum_{i=1}^N Q_i(\tau_i, a_i)\) 与全局联合价值 \(Q_{\mathrm{jt}}(s, \mathbf{a})\) 满足：

- **最优联合动作处对齐**：对于最优联合动作 \(\mathbf{a}^*\)，\(\sum_i Q_i(\tau_i, a_i^*) - Q_{\mathrm{jt}}(s, \mathbf{a}^*) + V_{\mathrm{jt}}(s) = 0\)；
- **非最优联合动作处受压制**：对于任意非最优联合动作 \(\mathbf{a} \neq \mathbf{a}^*\)，\(\sum_i Q_i(\tau_i, a_i) - Q_{\mathrm{jt}}(s, \mathbf{a}) + V_{\mathrm{jt}}(s) \le 0\)。

训练时将上述两项条件转化为辅助正则损失 \(\mathcal{L}_{\text{opt}}\) 与 \(\mathcal{L}_{\text{nopt}}\)，与全局 TD 损失共同优化，使分解网络在理论上能够覆盖更广泛的协同博弈结构。

## 参考文献

- Rashid, T., Samvelyan, M., De Witt, C. S., Farquhar, G., Foerster, J., & Whiteson, S. (2018). QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning. *ICML*. [提出单调混合网络与超网络架构]
- Sunehag, P., et al. (2018). Value-Decomposition Networks For Cooperative Multi-Agent Learning Based On Team Reward. *AAMAS*. [提出加性价值分解 VDN]
- Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments. *NeurIPS*. [提出集中训练分散执行的 MADDPG]
- Foerster, J., Farquhar, G., Afouras, T., Nardelli, N., & Whiteson, S. (2018). Counterfactual Multi-Agent Policy Gradients (COMA). *AAAI*. [提出反事实优势基线解决多智能体信用分配]
- Mahajan, A., Rashid, T., Samvelyan, M., & Whiteson, S. (2019). MAVEN: Multi-Agent Variational Exploration. *NeurIPS*. [引入潜变量与互信息最大化解决协同探索难题]
- Son, K., Kim, D., Kang, W. J., Hostallero, D., & Yi, Y. (2019). QTRAN: Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement Learning. *ICML*. [放宽单调性限制，提出通用 IGM 变换约束]
- Yu, C., et al. (2022). The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO). *NeurIPS*. [系统验证集中价值函数配合 PPO 在多智能体合作基准上的强劲表现]
- Samvelyan, M., et al. (2019). The StarCraft Multi-Agent Challenge (SMAC). *AAMAS*. [提出多智能体协同微操标准测试基准]
