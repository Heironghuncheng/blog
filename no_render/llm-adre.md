---
title: "LLM-ADRE 的启动与采样加速"
date: 2026-12-02T15:00:00+08:00
draft: false
featuredImg: ""
description: 'LaRes 中 WorkerFarm 与 PolicyReplica 如何拆开 SAC 的采样和更新'
tags:
  - LaRes
  - SAC
  - 强化学习
author: BLESS
scrolltotop: true
toc: true
mathjax: false
comments: false
---

# LLM-ADRE 的启动与采样加速

这是一份学习笔记。代码里的项目名是 LaRes，简历上的名称是 LLM-ADRE。笔记记录 `WorkerFarm` 和 `PolicyReplica` 怎样把采样和 SAC 更新拆开，以及两组已经确认的数字各自对应的机制。

**来源。** 进程分工来自 LaRes 代码，以及 LiuSphere/LaRes_remake 的 ADR-0002 和 ADR-0003。

## 两层循环

外层交出一段可执行的 Python 奖励函数。LLM 可以新生成一段，也可以改写已有的函数。内层用当前函数，以 SAC（Soft Actor-Critic）训练策略。

SAC 的更新从 replay 里读 transition。一条 transition 是一次环境交互留下的记录，其中包含 reward。采样负责把新的记录收进 replay，更新负责改 learner 里的网络。

## 进程分工

`WorkerFarm` 在 `agents/worker_farm.py`。它用 multiprocessing 的 spawn 并行跑多个 SAC learner。worker 的运行时是 `SacWorkerRuntime`，更新时调用 `SacAgent.update_network`。

spawn 会为每个 worker 新开一个 Python 解释器。主进程传过去的对象先被 pickle，再在子进程里还原。载荷越重，这一步越慢。

`PolicyReplica` 在 `agents/policy_replica.py`，放在主进程。它只保留 actor，不带 critic、target、optimizer 和 alpha 的状态。主进程和 worker 的分工如下。

| 进程 | 持有 | 工作 |
| --- | --- | --- |
| 主进程 | 训练环境、评估环境、`PolicyReplica` | 用 actor 副本做环境采样和评估 |
| worker | 本地构造的 SAC learner、numeric replay | 调用 `SacAgent.update_network` 做更新；不挂环境，不采样 |

## 启动载荷

现在送进 worker 的初始化载荷是一份小的 `SacSpec`，里面只有观测维度、动作维度和动作边界。worker 收到 `SacSpec` 之后，自己构造 SAC learner，并在本地建立 numeric replay。

更早的 Worker 路径在 Windows 的 spawn 里传递这些对象：`env`、`eval_env`、父进程已经创建好的 `SacAgent`、一份临时的 elite `SacAgent`、一个 Manager 代理，以及克隆出来的 replay。这些对象的 pickle 很重，worker 的启动也和环境的生命周期绑在一起。

5 个 worker 下确认的启动时间中位数，从约 20 秒降到约 5 秒。下降是因为 Windows spawn 不再把 `env`、`eval_env` 和完整的 learner 对象 pickle 进每个 worker。worker 只收到 `SacSpec`，在本地把 learner 建起来。

## 采样吞吐

5 个 worker 下确认的采样，从约 81 steps/s 到 140–150 steps/s。这组吞吐来自主进程用只有 actor 的 `PolicyReplica` 驱动环境采样，worker 只做 SAC 更新，不采样。

## 进程通信

主进程和 worker 的传输，后来从 `Manager.dict` 加上每 0.5 秒一次的轮询，改成每个 worker 一条阻塞的 `multiprocessing.Pipe`，协议带版本号。

上面两节的启动时间中位数和采样吞吐不记在这次传输更换上。

## 奖励函数切换后的 replay

外层换成新的奖励函数之后，replay 里已有的 transition 保留，reward 用新的奖励函数重算。切换时不清空 replay，也不重新采集旧轨迹。
