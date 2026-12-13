---
title: "PR52 cuda实践"
date: 2026-12-09T00:00:00+08:00
draft: false
featuredImg: ""
description: "读懂 Kinetic PR #52 所需的 CUDA 基础，以及 Phi-3 Mini 4K 的 96 维注意力实现。"
tags:
  - Kinetic
  - PR
  - CUDA
  - AI Infra
  - 推理引擎
author: BLESS
scrolltotop: true
toc: true
mathjax: true
comments: false
---

> **写给自己**
>
> 平时写 CPU 代码，很少在对齐、访存和分支上吃苦，多少是因为硬件和编译器联手给自己当了「双层保姆」。硬件这层，许多非对齐访问可以由硬件处理，缓存和预取能掩盖一部分访存延迟，分支预测和乱序执行也能消化一部分条件跳转的开销。编译器这层，GCC 和 LLVM 能把满足条件的 `for` 循环自动向量化，还可以在向量循环前处理几次标量迭代以对齐起点，或在末尾用标量循环收掉不足一个向量宽度的零头。
>
> 到了 GPU 上，别指望这两层保姆还会包办同样的事。GPU 把更多芯片资源留给并行计算，硬件能合并同一 Warp 发出的访存请求，合并得好不好还得看各 lane 实际访问哪些地址。CUDA 编译器可以分配寄存器、展开循环，也能在条件满足时生成宽加载。线程怎么分工、共享内存怎么排、每个线程的实际地址能不能满足宽加载的对齐要求，这些都得在写算子时想清楚。
>
> 就算在 CPU 上，深入到 OpenBLAS 或手写 SIMD 算子，对齐、向量化和分块也一个都跑不掉。写 CUDA 时，这些就是写出一个及格算子的基本功。别带着 CPU 代码写惯了的「保姆思维」下手，等到性能雪崩才回头看地址怎么排、Warp 怎么走。

Kinetic 原先在创建 CUDA KV Cache 时只放行 `64 / 128 / 256 / 512` 四种注意力头宽，直接拒绝了微软 Phi-3 Mini 4K 的 96 维头宽，并触发层放置逻辑将所有候选层撤回宿主侧，最终在 CLI 报出极具误导性的 `no layer fits on the device`。[PR #52](https://github.com/Veloresearch/kinetic/pull/52) 在不把维度补齐（padding）到 128、不改动 GGUF 模型加载器、也不回退到 CPU 的前提下，为 96 维补齐了原生的 `prepare → chunk → combine` 执行路径（CPU 侧模型族接入见 [PR #39 复盘]({{< relref "/posts/2026/11/kinetic-pr.md" >}})）。

本文先讲读代码要用到的 C++、CUDA 和在线 Softmax，再看 `attention.cuh` 中为 96 维新增的入口、Chunk 分工和 Combine 尾部处理，最后看实测步骤和结果。

# 前置知识

## C++ 与 CUDA 源码语法

设备代码可以用 C++ 模板、结构体和类型转换。本节把读内核最常见的五组语法拆开讲。

### 1. 指针算术与 `reinterpret_cast`

**出处：** 菜鸟教程[《C++ 指针的算术运算》](https://www.runoob.com/cplusplus/cpp-pointer-arithmetic.html)；cppreference 的 [`reinterpret_cast`](https://zh.cppreference.com/w/cpp/language/reinterpret_cast)（[英文页](https://en.cppreference.com/cpp/language/reinterpret_cast)）；NVIDIA [《CUDA 性能指南》](https://developer.nvidia.cn/blog/cuda-performance-guide-cn/)第 5.3.2 节。

**1. KV Cache 的存储格式与计算权衡**

大模型推理计算 Attention 时，CUDA 核函数需要从显存中读取历史 token 的 Key 和 Value 向量（即 KV Cache）。由于 KV Cache 的显存占用随保留的历史 token 数增加而增长，推理引擎通常在未量化与量化格式之间进行权衡。常规的 `f16` 格式每值占 2 字节，相较于 4 字节的 `f32` 虽已减半，但在转换过程中会引入舍入误差。为进一步压缩空间，`q8_0` 将连续 32 个值划为一个缩放块：块内每值以 1 字节的有符号整数（`int8_t`）存储，整块共享一个 2 字节的 `f16` 缩放因子，读取时通过整数与缩放因子相乘来还原近似值。由于块内共用同一把「尺子」，当数值分布范围较大时，刻度间距会被迫拉大，原值之间的细微差异也因此更难保留。

仅计算 KV Cache 自身的数据与缩放因子，每 32 个值在 `f16` 下占用 \(32 \times 2 = 64\) 字节，在 `q8_0` 下占用 \(32 \times 1 + 2 = 34\) 字节，存储开销减少约 46.9%。若 K、V 尺寸相同且仅量化其中一边，总占用从 128 字节降至 98 字节，减少约 23.4%。量化减少了要搬运的数据，但写入时增加量化开销，读取时增加反量化开销。最终对推理速度与输出质量的影响，要在具体负载上实测验证。此外，低于 8 位的量化也有其他设计思路，例如 Liu 等人在 ICML 2024 提出的 [KIVI](https://proceedings.mlr.press/v235/liu24bz.html)，便采用了不同的分组策略来分别量化 K 和 V。

**2. 四字节对齐与访存约束**

四字节对齐（4-byte alignment）是指数据在内存或显存中的起始地址是 4 的整数倍，即 `address % 4 == 0`。反映在十六进制地址上，末位只能是 `0`、`4`、`8` 或 `C`，对应的二进制末两位恒为 `00`。例如，`0x1000`、`0x1004`、`0x1008` 均满足四字节对齐，而 `0x1002`、`0x1006` 只满足两字节对齐。

可以把地址画成一排格子，每四字节画一条线。一个 4 字节值从 `0x1004` 开始，覆盖 `0x1004..0x1007`，正好落在两条线之间；若从 `0x1006` 开始，则覆盖 `0x1006..0x1009`，跨过了 `0x1008` 这条线。这些线只是用来检查自然对齐的地址边界。单条 4 字节 CUDA 加载要求起点落在这条边界上；整个 Warp 的多个加载会合并成多少内存事务，则是另一层问题，要看各 lane 实际访问的地址（见 NVIDIA [《CUDA 编程指南》访存合并一节](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#coalesced-global-memory-access)）。

声明变量或结构体时，编译器会按类型的 `alignof` 要求安排地址，必要时在结构体中插入填充。手动切分显存缓冲区时，需要自己检查最终地址。例如，用 `reinterpret_cast` 将 `const __half*` 转为 `const __half2*`，转换既不会验证偏移，也不会把原地址移到四字节边界。若实际在 `0x1006` 按 `__half2` 解引用，就违反了目标类型的对齐要求。对未自然对齐的访存指令，[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#addresses-as-operands) 不规定访问结果：可能报 `misaligned address`，也可能读错，不能指望每次都有错误提示。

**3. 通用缓冲区接口与裸指针转换**

为使同一套接口兼容 `f16`、`q8_0` 等缓存格式，可以先用 `const void*` 传值缓冲区的地址，再另行传递格式信息。所谓的「裸」，是指指针缺少 `std::unique_ptr<T>`、`std::shared_ptr<T>` 这类封装所有权与释放规则的智能指针包装，而非没有类型；`int*`、`__half*` 和 `const void*` 均属裸指针，本身不负责自动释放内存，常用于借用外部管理的缓冲区。`void*` 虽俗称「无类型指针」，准确地说则是指针本身有类型，但未指定所指对象的具体类型。

可以将缓冲区地址视为储物格编号，将编译器掌握的指针类型视为尺子：类型并非随地址存放的运行时标签，而是在编译期决定了 `+1` 跨过多少字节以及解引用时按何种类型读取。正因缺少这把尺子，`const void*` 可以传递、复制或与 `nullptr` 比较，但在标准 C++ 中无法直接执行 `*cache` 或 `cache + 1`（见 C++ 草案的[复合类型](https://eel.is/c++draft/basic.compound)与[加减运算](https://eel.is/c++draft/expr.add)）。

确定存储格式后，可以用 [`static_cast`](https://eel.is/c++draft/expr.static.cast) 将 `const void*` 转为对应的对象指针，例如 `const int8_t* values = static_cast<const int8_t*>(raw);`。该转换表达式会生成一个带目标类型的指针值，原变量 `raw` 仍为 `const void*`。转换本身既不会检查缓冲区内实际存放了什么，也不会移动或换算底层数据，调用方必须确保所选类型与实际存储格式一致。

**4. 线程定位、向量化读取与指针偏移**

确定数据类型与对齐约束后，每个 CUDA 线程从缓冲区基址偏移到自己负责的元素起点。`__half` 存一个 16 位浮点值，`__half2` 将相邻两个 `f16` 组成一个 4 字节值。满足自然对齐等访问要求时，可以用一次 32 位加载读取一对，省去分别加载两个元素的指令；具体指令数要看编译产物。这和后续计算的精度是两件事：可以转成两个 `float` 后分别计算，也可以显式调用 [`__hmul2`、`__hadd2`](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html) 做成对半精度运算。一次读两个元素不代表之后自动执行半精度运算，也不保证整段推理加速。

将显存视为按字节编号的连续储物格：在合法数组范围内，`p + i` 的字节偏移量为 `i * sizeof(*p)`，`p[i]` 等价于 `*(p + i)`（访问时下标须位于数组边界内）。在以下 CUDA 示例中，`const int8_t*` 每次 `+1` 跨 1 字节，`const __half*`（单个 `f16` 值）跨 2 字节，`const __half2*`（一对 `f16` 值）与 `const unsigned*`（此处为 32 位无符号整型）均跨 4 字节。

以基址 `0x1000` 的 `f16` 缓冲区为例，`h0` 占 `0x1000..0x1001`，`h1` 占 `0x1002..0x1003`，依此类推，`at` 为从 0 开始计数的单个 `f16` 元素下标。当 `at = 2` 时，先转为 `const __half*` 再加 `at`，跨过 \(2 \times 2 = 4\) 字节落到 `h2` 的起始地址 `0x1004`，最后构造用于成对访问的指针：

```cpp
const __half* values = static_cast<const __half*>(cache);
const __half* start = values + at;  // at 按单个 f16 计数
const __half2* pairs = reinterpret_cast<const __half2*>(start);
```

若先转为 `const __half2*` 再执行 `+ 2`，按向量步长算就跨过 \(2 \times 4 = 8\) 字节到达 `0x1008`，指向 `h4` 和 `h5` 所在位置。两处地址均满足四字节对齐，但只有 `0x1004` 是目标起点。若使用向量指针进行偏移，下标须按「第几对」换算，缓冲区也要允许按向量数组访问。

`reinterpret_cast` 改变后续使用的指针类型，本身不读取、搬运或换算数据，也不会把不对齐的地址修成可访问的地址。随后通过解引用或下标读取时，必须同时满足数组边界、地址对齐与 C++ 的[对象访问规则](https://eel.is/c++draft/basic.lval#def:type-accessible)。例如，将指向 `int` 的指针 `p` 强转为 `float*` 并直接读取属于未定义行为，即便二者同宽且地址对齐；若需换算数值，应先按 `int` 读取再执行 `static_cast<float>(*p)`。在同一块缓冲区中，若 `at = 3`，`values + at` 能准确指向 `h3` 的起始地址 `0x1006`，却不能在此解引用 `const __half2*` 做对齐的成对访问。`at = 2` 先转换后偏移错在步长单位，`at = 3` 则是地址算对了，却不满足读取类型的对齐要求。

### 2. 非类型模板参数、编译期常量与 `if constexpr`

**出处**　菜鸟教程[《C++ 模板》](https://www.runoob.com/cplusplus/cpp-templates.html)的「函数模板」、cppreference 的[「非类型模板形参」](https://zh.cppreference.com/w/cpp/language/template_parameters)与 [`constexpr`](https://zh.cppreference.com/w/cpp/language/constexpr)、C++ 工作草案的[模板实参推导](https://eel.is/c++draft/temp.deduct.call)和 [`if constexpr` 规则](https://eel.is/c++draft/stmt.if)、Python 官方文档的 [`functools.partial`](https://docs.python.org/3/library/functools.html#functools.partial)、NVIDIA [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)的「Register Pressure」「Local Memory」和「Integer Arithmetic」。

**1. 模板与非类型参数的机制**

在 Python 这类动态类型语言中，同一个 `max_of(a, b)` 可以接收整数或浮点数，比较操作在运行时根据实参的实际类型完成。C++ 的参数类型在编译时确定。要分别保留 `int` 和 `float` 两种类型，可以为 `max_of` 手写两个重载，但需要重复相同的比较逻辑。函数模板用 `template <typename T>` 把类型抽成占位符 `T`，让两个版本共享一份函数体。调用时可以显式写 `max_of<int>(a, b)` 或 `max_of<float>(a, b)`，也可以直接写 `max_of(a, b)` 让编译器推导 `T`。例如，若函数形参是 `T a, T b`，两个 `int` 实参会推导出 `T = int`。实例化得到的是具体的函数版本。若编译器把简短的函数体内联到调用处，最终二进制可能省去独立的函数体和调用指令。

模板的尖括号也能接收编译期确定的值，例如整数和布尔值。`template <int E, int HD, bool TAIL>` 声明了三个非类型模板形参（Non-type Template Parameters）。在下面的 CUDA 示例中，`E` 是每个线程处理的元素数，`HD` 用头宽表示每个块覆盖的元素数，`TAIL` 决定是否生成尾部边界检查。每组实参都确定一个具体版本，例如 `<4, 96, false>` 对应每线程处理 4 个元素、每块覆盖 96 个元素，并省去尾部检查。

可以用 Python 的 `functools.partial` 理解「先固定一部分参数」这个动作。例如，`max_with_10 = partial(max_of, 10)` 预先绑定第一个实参，调用 `max_with_10(3)` 时，它仍会调用原来的 `max_of(10, 3)`。C++ 的非类型模板参数在实例化时就把值确定下来，编译器可以据此生成专用代码，这与部分求值的思路相似。在 CUDA 示例里，固定 `E = 4` 让编译器知道循环只迭代四次，有机会展开循环并把固定下标的临时值分配到寄存器。固定 `TAIL = false` 则会让 `if constexpr` 丢弃对应的边界检查。循环最终怎样展开、占用多少寄存器，取决于编译结果。

**2. CUDA 核函数调用中的三种括号**

下面这行 CUDA 启动代码依次用了模板实参、启动配置和普通实参：

```cpp
my_kernel<4, 96, true><<<grid, block>>>(data_ptr, n);
```

`<4, 96, true>` 是模板实参，编译器据此实例化 `E = 4`、`HD = 96`、`TAIL = true` 的版本。这个位置要求值在编译期可确定，不能直接放入程序运行后才读到的 `head_dim`。`<<<grid, block>>>` 是 CUDA 启动配置，指定本次发射的网格和线程块大小。最后的 `(data_ptr, n)` 是普通函数实参：每次启动时传入实际的显存缓冲区地址与元素数量。

**3. 编译期常量与分支裁剪的规则**

编译器已知 `E = 4` 和 `HD = 96`，因此 `constexpr int TOTAL = E * HD;` 可以在编译期求得 `384`，无需 GPU 运行时再做这次乘法。`constexpr` 用于函数时，表示它在实参与求值过程都满足常量表达式规则时，可以参与编译期求值；用普通运行时变量调用时，仍可以按普通函数执行。

`if constexpr` 则用来决定实例化哪个分支。下面的示例以 `block = HD / E` 个线程覆盖 `HD` 个元素；用 `<4, 96, true>` 启动时，每块 24 个线程，每个线程依次处理四个元素。若 `n` 不是 96 的倍数，最后一块可能出现越界的元素。检查要放在循环里，因为一个线程负责的四个元素也可能只有一部分有效：

```cpp
template <int E, int HD, bool TAIL>
__global__ void my_kernel(float* x, unsigned n) {
    static_assert(HD % E == 0);
    const unsigned first = blockIdx.x * HD + threadIdx.x * E;

    #pragma unroll
    for (unsigned j = 0; j < E; ++j) {
        const unsigned i = first + j;
        if constexpr (TAIL) {
            if (i >= n) continue;
        }
        x[i] += 1.0f;
    }
}
```

实例化 `<4, 96, false>` 时，`if constexpr` 丢弃包含 `if (i >= n)` 的分支，调用方须保证每块访问的 96 个位置都有效。实例化 `<4, 96, true>` 时，仍要用本次传入的 `n` 判断每个 `i` 是否越界。编译期决定的是**要不要检查**，检查结果仍取决于运行时数据。普通 `if (TAIL)` 的恒定条件也可能被优化掉；`if constexpr` 的区别在于未选中的分支不被实例化，这是语言规则。

**4. 编译期特化对 CUDA 代码生成的影响**

编译期选定专用路径后，内层循环不必反复判断执行模式；依赖运行时数据的判断仍可能保留。若整个 Warp 的线程都走同一个分支，这次判断不会造成 Warp 内发散。编译器还要为整个核函数分配寄存器，因此运行时很少执行的分支也可能影响内核的寄存器用量。去掉无用路径有机会降低寄存器压力；寄存器本来限制驻留 Warp 数时，降低用量才可能提高占用率。若寄存器不够，部分值可能溢出到本地内存。

`E = 4` 让编译器预先知道循环次数，有利于展开循环，也有机会将 `float tmp[E]` 里按固定下标访问的元素拆成独立的寄存器值。若下标是动态的、数组太大或寄存器压力太高，数组仍可能落到本地内存。标准 C++ 不能直接用普通运行时形参作为这种局部数组的长度。

固定除数也能帮助简化整数运算。例如，无符号下标除以 `128` 可用右移 7 位表达；除以 `96` 不能用一次右移替代，但编译器可能用常数乘法、移位和必要的修正代替通用除法。实际指令要看目标架构与编译产物。

**5. 主机端分派与实例化开销的权衡**

`head_dim` 或 `n` 在运行时才能确定时，可以让 CPU 先用 `if` 或 `switch` 做一次分派，再启动已实例化的 GPU 核函数。继续用前面的例子，假设 `n > 0`，CPU 根据 `n % 96` 决定启动带尾部检查还是不带尾部检查的版本：

```cpp
const unsigned block = 24;                      // 96 / 4
const unsigned grid = n / 96 + (n % 96 != 0);    // 向上取整
if (n % 96 != 0) {
    my_kernel<4, 96, true><<<grid, block>>>(data_ptr, n);
} else {
    my_kernel<4, 96, false><<<grid, block>>>(data_ptr, n);
}
```

特化也有成本。若将 10 种 `E`、10 种 `HD` 与 2 种 `TAIL` 作笛卡尔积并全部实例化，就有 \(10 \times 10 \times 2 = 200\) 个版本。更多实例通常增加编译和代码体积的开销，但实例数与最终体积或耗时并非简单的线性关系。只为实际用到的参数组合提供专用入口，就不必生成整套组合。

### 3. 结构体内存布局与跨语言对齐

**出处：** 菜鸟教程[《C++ 结构体》](https://www.runoob.com/cplusplus/cpp-data-structures.html)、cppreference 的 [`alignas`](https://zh.cppreference.com/w/cpp/language/alignas)、[C++ 工作草案中的对齐规则](https://eel.is/c++draft/basic.align)、NVIDIA [《CUDA 性能指南》](https://developer.nvidia.cn/blog/cuda-performance-guide-cn/)第 5.3.2 节及 [CUDA 内置向量类型](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#built-in-types)、[The Rust Reference 的类型布局](https://doc.rust-lang.org/reference/type-layout.html#representations)。

对齐约束适用于各种对象，包括栈上的变量、放在 `malloc` 或 `cudaMalloc` 所分配空间里的对象，以及数组里的每个元素。若类型的对齐要求是 `A` 字节，该类型对象的起始地址就要是 `A` 的整数倍。常见的 64 位环境中，`char` 和 Rust 的 `u8` 按 1 字节对齐，`short` 和 CUDA 的 `__half` 通常按 2 字节对齐，`int` 和 `float` 通常按 4 字节对齐，指针和 `int64_t` 通常按 8 字节对齐，CUDA 的 `float4` 按 16 字节对齐。基本类型的大小与对齐值经常相同，具体数值由目标平台和类型决定，可以用 `sizeof` 与 `alignof` 分别检查。分配函数返回的基址有各自的对齐保证。把一整块缓冲区切成几段时，每段的实际起点仍须满足所存放类型的对齐要求。

`struct` 把不同类型的字段放进同一块连续内存。以普通 C++ 标准布局结构体为例，字段按声明顺序排布。当前偏移不能被下一字段的对齐值整除时，编译器在字段之间插入填充字节（Padding）。最后一个字段结束后，还可能需要补齐结构体末尾，使 `sizeof` 成为结构体自身对齐值的整数倍。这样数组中下一个元素即使紧接着开始，也仍然对齐。在 `unsigned` 占 4 字节且按 4 字节对齐的平台上，下面的 `Header` 就包含 3 个内部填充字节。

```cpp
struct Header {
    char tag;      // 偏移 0，占 1 字节
                   // 偏移 1..3：编译器插入 3 字节填充
    unsigned len;  // 偏移 4，占 4 字节
};                 // 结构体总大小 8 字节
```

普通结构体在目标 ABI 下通常采用成员中最严格的对齐值。可以用标准 C++ 的 `alignas(16)` 或 CUDA 的 `__align__(16)` 提高对齐要求。修饰类型时，数组元素的步长也会按该类型的对齐值补齐。例如，把 `Header` 声明为 `struct alignas(16) Header` 后，在同一平台上，字段偏移仍是 0 和 4，末尾补到 16 字节。手动计算的子区间地址仍需单独满足对齐要求。例如，从按 16 字节对齐的基址加 2 字节，所得地址不满足四字节对齐。

Rust 的默认结构体布局允许编译器重排字段来减少填充。以声明顺序为 `u8`、`u32`、`u8` 的结构体为例，假设 `u32` 按 4 字节对齐。按声明顺序排布时，字段偏移是 0、4、8，末尾补到 12 字节。如果把 `u32` 排到最前面，两个 `u8` 紧跟其后，字段可占据偏移 0、4、5，末尾只需补 2 字节，总大小为 8 字节。这个例子展示了重排能省下多少空间，Rust 的默认布局允许这种安排，但不承诺选定这个顺序。

当 Rust 与 CUDA C++ 共用结构体参数时，Rust 端用 `#[repr(C)]` 按声明顺序和目标平台的 C ABI 排布字段。外层的 `#[repr(C)]` 只影响外层字段的位置。若某字段本身是两端共有的结构体，内层也应独立声明兼容的布局。两端用定宽整数类型对应字段，例如 Rust 的 `u32`、`i64` 分别对应 C++ 的 `uint32_t`、`int64_t`，再核对实际对齐值与字段偏移。

核函数访问字段时直接使用编译期算好的字节偏移。以上面的 `Header` 为例，如果 Rust 端把 `len` 放到偏移 0，而 CUDA 端仍从偏移 4 读取，核函数可能把 `tag` 和填充字节读成长度，算出错误结果却没有立即报错。设备指针错位时，拼出来的地址还可能导致非法访存。可以在两端用编译期断言核对总大小、对齐值和关键字段的偏移，C++ 对应 `sizeof`、`alignof`、`offsetof`，Rust 对应 `size_of`、`align_of`、`offset_of!`。例如，两个 4 字节字段交换顺序后，总大小和对齐值可以完全相同，只有字段偏移的检查能发现这类错位。

### 4. 预处理器宏展开与内核入口生成

**出处**　菜鸟教程[《C++ 预处理器》](https://www.runoob.com/cplusplus/cpp-preprocessor.html)、C++ 工作草案的[宏替换](https://eel.is/c++draft/cpp.replace)、[语言链接](https://eel.is/c++draft/dcl.link)和[模板声明](https://eel.is/c++draft/temp.pre)、[Itanium C++ ABI](https://itanium-cxx-abi.github.io/cxx-abi/abi.html)、NVIDIA 的 [CUDA Driver API 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)和 [NVRTC 符号名称说明](https://docs.nvidia.com/cuda/nvrtc/#accessing-lowered-names)。

`#define` 宏在 C++ 语法解析之前执行预处理记号（token）替换。遇到带参数的宏时，预处理器把实参对应的记号代入宏体。变量的类型和表达式的含义由后续编译阶段处理。

定义 `#define TWICE(x) ((x) + (x))` 后，`TWICE(a + b)` 会展开为 `((a + b) + (a + b))`。参数外侧的括号把每次代入的 `a + b` 保持为一个整体，宏体的外层括号则让 `3 * TWICE(a + b)` 里的 `3` 乘整个和。求值次数取决于展开后的表达式。比如 `TWICE(i++)` 展开为 `((i++) + (i++))`，`+` 的两个操作数对同一个 `i` 的修改没有先后顺序，在 C++ 中会产生未定义行为。

宏也常用于批量生成不同名称的 CUDA 内核入口。ABI（应用程序二进制接口）是编译产物之间共同遵守的底层约定，涵盖参数传递、数据布局与符号命名等规则。语言链接（Language Linkage）指定函数名及函数类型采用哪种语言的互操作约定。C++ 支持重载和模板，编译器通常按所用 ABI 把参数类型、模板实参等信息编码进符号名，以区分同名函数和不同的模板实例。这叫符号修饰（Name Mangling）。CUDA 的普通核函数入口可以用 `extern "C"` 指定 C 语言链接，让模块保留约定的入口名。函数模板不能声明为 C 语言链接。宿主端调用 `cuModuleGetFunction` 时要传入模块中的实际入口名，也可以使用修饰名，只要传入准确的字符串。

为了让 Rust 端按约定名称查找内核，可以把算法写在 `__device__` 函数模板里，再提供一层 `extern "C" __global__` 包装。`__device__` 函数由 GPU 设备代码调用，`__global__` 则提供可从主机端启动的 GPU 内核入口。Rust 端先通过 `cuModuleGetFunction` 拿到入口句柄，再通过 `cuLaunchKernel` 启动。下面假设 `my_kernel_impl` 已定义为 `__device__` 函数模板。宏用记号拼接运算符 `##` 生成各自的入口名，同时把同一组实参填入函数体。

```cpp
#define DEFINE_KERNEL_ENTRY(E, HD, TAIL)                      \
    extern "C" __global__ void my_kernel_##E##_##HD##_##TAIL( \
        float* x, unsigned n) {                              \
        my_kernel_impl<E, HD, TAIL>(x, n);                    \
    }

DEFINE_KERNEL_ENTRY(4, 96, true)
DEFINE_KERNEL_ENTRY(4, 96, false)
```

第一行宏调用生成 `my_kernel_4_96_true`，函数体调用带尾部检查的 `my_kernel_impl<4, 96, true>`。第二行生成 `my_kernel_4_96_false`，函数体调用 `my_kernel_impl<4, 96, false>`。预处理阶段展开的是两份包装函数的源码。后续编译阶段才根据函数体的调用实例化设备函数，并让其中的 `if constexpr` 按 `TAIL` 裁剪分支。

后文 PR #52 的 `ATTN_CHUNK_KERNEL(NAME, G, DISPATCH)` 直接接收完整的入口名，例如 `attn_chunk_96_1`。宏把这个名字代入 `extern "C" __global__ void NAME(AttnArgs a)`，代码库里也可以直接用入口名全局搜索。

### 5. CUDA 修饰符与循环展开指令

**出处：** Ken He，NVIDIA 中文[《附录 B：对 C++ 扩展的详细描述》](https://developer.nvidia.cn/blog/c-expansion-cn/)，B.1.1、B.1.2、B.1.5、B.2.5 与 B.36。

在 CUDA C++ 中，函数执行空间修饰符用来说明函数在哪里运行、怎样调用。`__global__` 声明在 GPU 上执行的内核入口，返回类型必须为 `void`；从主机端启动时，要指定网格（Grid）与线程块（Block）大小，启动调用通常先于 GPU 完成而返回。单独使用 `__device__` 则声明只在设备端执行、由设备代码调用的函数。设备函数还可以配合 `__forceinline__`，让 `nvcc` 在同一编译单元中把函数体展开到调用处，省去单独的调用与返回，也让编译器有机会把调用者和函数体一起优化。

`__restrict__` 给编译器的是访问内存时的别名承诺。例如，核函数若用它声明输入和输出指针，并依赖「写输出不会改到输入」来复用已经读入的值，调用方就不能让读写访问以违反该承诺的方式落到同一块内存。编译器不会在运行时替你检查。满足约束时，编译器可以把已加载的值留在寄存器里，省去重复读取；只读的 `const T* __restrict__` 内核参数也可帮助编译器选择只读缓存加载。`const T*` 本身只禁止通过这个指针写入，不能保证其他指针不会修改同一块内存。

`#pragma unroll` 作用于紧随其后的循环。省略参数且编译器已知迭代次数时，可以把循环完全展开为连续的循环体；`#pragma unroll 16` 指定展开因子为 16，`#pragma unroll 1` 则明确禁止展开。展开能减少循环计数与跳转，也可能增大代码体积，让更多临时值同时占用寄存器。禁止展开可以用来比较取舍，但是否降低寄存器用量、是否更快，仍要看编译产物和实测。

## CUDA 执行模型、访存对齐与同步原语

阅读 CUDA 核函数时，可以先找出网格如何将任务划分给线程块，再看 SM 如何调度 Warp、同一条访存指令上的 lane 各自读取哪些地址。遇到需要协作的代码，区分 Warp 内的寄存器交换和线程块内的共享内存同步；遇到多个核函数之间的数据依赖，则看它们提交到了哪一条 Stream。

### 1. 网格、线程块与边界处理

**出处：** Mark Harris，[《CUDA 入门教程：更简单的介绍 (更新版)》](https://developer.nvidia.cn/blog/even-easier-introduction-cuda-2/)，「从简单开始」「获取线程」「突破限制」；[CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)。

CPU 上的串行向量加法可以用一条循环逐项遍历数组，GPU 则能把独立的元素分给许多线程处理。在 CUDA 编程模型中，一次核函数启动对应一个网格（Grid），Grid 由若干线程块（Block）组成，每个 Block 又包含若干线程（Thread）。一个 Block 会整体分配到同一个流式多处理器（SM）上执行。同一 Block 内的线程可以读写本块的片上共享内存，并在块内屏障互相等待；不同 Block 有各自的共享内存，普通内核也不能假定不同 Block 的执行先后。这让调度器可以根据可用的 SM 分发同一网格里的 Block，不必为不同数量的 SM 重写分工逻辑。

主机端通过 `<<<grid, block>>>` 指定启动规模，核函数可用内置变量 `gridDim` 和 `blockDim` 读取网格与线程块的尺寸。若只启动 `<<<1, 256>>>`，这次启动只有一个 Block，因此最多用到一个 SM。一维网格中，每个线程可用块号 `blockIdx.x`、块长 `blockDim.x` 和块内编号 `threadIdx.x` 计算起始下标 `first = blockIdx.x * blockDim.x + threadIdx.x`。如果数组比启动的总线程数更长，线程处理完自己的第一个元素后，以 `step = gridDim.x * blockDim.x` 为步长继续处理 `first + step`、`first + 2 * step` 等位置。这个模式叫网格跨步循环（Grid-Stride Loop）。线程数少于元素数时，每个线程可以处理多项；线程数多于元素数时，起始下标越界的线程不会进入循环。

下面的向量加法用循环条件限制读写范围。

```cpp
__global__ void add_to(float* dst, const float* src, int count) {
    const int first = blockDim.x * blockIdx.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    for (int pos = first; pos < count; pos += step) {
        dst[pos] += src[pos];
    }
}
```

若希望首轮就覆盖全部元素，主机端可用 `blocks = (count + threads - 1) / threads` 向上取整。以 `count = 70`、`threads = 64` 为例，启动两个 Block、共 128 个线程。Block 0 处理下标 `0..63`；Block 1 从 `64` 开始，只有前 6 个线程满足 `pos < 70`，其余 58 个线程跳过循环体。逐元素加法没有线程间依赖，跳过计算或直接返回都可以。若核函数中还有共享内存协作，则要先分清哪些线程仅仅没有输出，哪些线程不再承担任何协作任务；没有输出的线程仍可能需要搬运数据或到达屏障。

### 2. Warp 调度、SIMT 分支发散与 SM 占用率

**出处**　Ken He 的[《CUDA 编程手册系列第四章：硬件的实现》](https://developer.nvidia.cn/blog/cuda-hardware-cn/)第 4.1 节、NVIDIA CUDA Programming Guide 的 [SIMT 执行模型](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#simt-execution-model)和 [Warp 同步函数](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-synchronization-function)、[CUDA Best Practices Guide 的占用率章节](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)。

Warp（线程束）是流式多处理器（SM）分组调度线程的基本单位。SM 接到一个线程块（Block）后，按块内线程的线性编号将每连续 32 个线程编为一个 Warp。一维块中的线性编号是 `threadIdx.x`，二维块中则是 `threadIdx.x + blockDim.x * threadIdx.y`。一个 64 线程的 Block 被划分为 `0..31` 和 `32..63` 两个 Warp。线程在所属 Warp 内的局部编号称为 lane，范围是 `0..31`，因此块内线程 8 和线程 40 都是各自 Warp 中的 lane 8。如果 Block 的线程数不是 32 的倍数，最后一个 Warp 就会有空闲的 lane 槽位。

在 SIMT（单指令多线程）执行模型下，同一条 Warp 指令由当前参与的 lane 执行，各 lane 使用自己的寄存器，并可以访问不同的地址。例如，执行 `val = input[i]` 时，每个 lane 的 `i` 可以不同。同一个 Warp 内的线程若在 `if/else` 中走向不同的路径，调度器会分批发射各路径上的指令。每条指令只对正在执行该路径的 lane 生效，其余 lane 暂时被屏蔽，这叫分支发散（Warp Divergence）。不同 Warp 的控制流由调度器独立安排。以 64 线程的一维 Block 为例，下面两条条件分别让线程在 Warp 之间和 Warp 内部分开。

| 条件表达式              | Warp 0（线程 `0..31`） | Warp 1（线程 `32..63`） |
| ----------------------- | ---------------------- | ----------------------- |
| `threadIdx.x < 32`      | 32 真，无发散          | 32 假，无发散           |
| `threadIdx.x % 32 < 24` | 24 真、8 假，发生发散  | 24 真、8 假，发生发散   |

被屏蔽的 lane 只是跳过当前指令，仍会继续执行自己路径上的指令。自 Volta 架构起，独立线程调度为每个线程维护自己的程序计数器（PC）和执行状态，允许 Warp 内的线程分组、交错执行。正确性不能依赖真分支先执行，也不能依赖线程离开分支时自动会合。例如，同一 Warp 的若干 lane 写入共享内存、其他 lane 读取时，可以让读者和写者在两次访问之间用相同的掩码调用 `__syncwarp(mask)`，使参与者会合，并在它们之间建立内存顺序。

SM 的驻留容量决定能同时保留多少 Warp 的执行状态。例如，支持 2048 个驻留线程的 SM 最多可以容纳 64 个 Warp。同一时钟周期内能发射多少条指令、完成多少次运算，则取决于微架构、指令类型和执行单元数量。当一个 Warp 等待全局内存返回数据时，调度器可以在有发射机会时选一个已经就绪的 Warp，继续使用执行单元，从而掩盖等待延迟。驻留 Warp 的寄存器状态保存在 SM 片上，调度器改为发射另一个 Warp 的指令时，无需把等待者的寄存器状态保存到显存。

占用率（Occupancy）是 SM 上实际驻留的 Warp 数与硬件允许的最大驻留 Warp 数之比，受线程块大小、单线程寄存器用量、共享内存用量及每个 SM 能驻留的 Block 数上限约束。Lane 利用率看的是一条指令上有多少 lane 在做有效工作。例如，某条加载指令只有 24 个 lane 参与，有效 lane 占 `24 / 32 = 75%`，占用率仍把它计作 1 个驻留 Warp。驻留 Warp 多，调度器有更多机会找到就绪的指令，实际每条指令用了多少 lane 仍取决于 Warp 内的工作分配。

### 3. 全局内存自然对齐与 Warp 访存合并

**出处**　NVIDIA 中文[《CUDA 编程手册系列第五章：性能指南》](https://developer.nvidia.cn/blog/cuda-performance-guide-cn/)第 5.3.2 节、[NVIDIA 向量化访存示例](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)、[CUDA Best Practices Guide 的全局内存访存合并章节](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)、[Nsight Compute Profiling Guide 的内存指标章节](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#memory-workload-analysis)。

大模型自回归解码需要反复读取历史 token 的 KV Cache。上下文越长，每次解码可能需要搬运的数据越多，实际瓶颈取决于负载和内核实现。若一个线程负责多个连续元素，可以用向量化加载减少访存指令。例如，读取一个 `float4` 可以用一条 128 位加载指令把四个 `float` 搬到寄存器，在部分架构的 SASS 中可见 `LDG.E.128`，具体指令以反汇编为准。

标量加载仍然合法，也可以在 Warp 内合并。若每个线程要依次读取多个窄元素，例如 2 字节的 `f16` 或 1 字节的 `int8`，逐元素读取需要发射更多加载指令，也可能增加地址计算。每周期能发射和处理的访存指令有限，所以有些内核会先碰到指令吞吐上限，此时显存带宽还有余量。把线程本来就要读的相邻元素合成一次加载，可以用更少的指令搬运同样多的有效数据。

自然对齐（Natural Alignment）约束的是单线程一次加载的地址。宽度为 1、2、4、8 或 16 字节的单条全局内存加载要求起始地址是该宽度的整数倍。例如，想一次读两个 `__half` 或四个 `int8_t`，起始地址 `0x1000` 满足四字节对齐，往后偏移 6 字节得到的 `0x1006` 只满足两字节对齐。`reinterpret_cast` 成四字节类型的指针不会调整地址。可以调整数据布局或线程分工以满足宽加载的对齐要求，也可以在该位置使用满足对齐要求的窄加载。

访存合并（Coalescing）关注同一条指令上所有参与加载的 lane。以计算能力 6.0 及以上的设备为例，可以按地址覆盖的 32 字节扇区（sector）计算合并效果。若 `base` 按 32 字节对齐，32 个 lane 分别从 `base + 4 * lane` 读取 4 字节，128 字节的有效数据恰好覆盖 4 个扇区。若步长改为 `base + 32 * lane`，每个 lane 的地址仍然四字节对齐，但整个 Warp 会请求 32 个扇区，每个扇区只用到 4 字节。两种情况下单线程地址都对齐，Warp 请求的扇区数却相差 8 倍。

用 Nsight Compute 看这两种访问时，先看 Warp 的请求覆盖了多少扇区，再看请求在 L1、L2 的命中情况，最后看实际从显存读回的字节数。部分加载可以绕过 L1，在 L2 命中的读取也无需访问显存。扇区数的差异反映地址分布，实际显存流量还取决于缓存命中与数据重用。这样可以沿着请求路径定位问题，例如确认额外流量来自跨步访问覆盖的扇区，还是频繁的 L2 未命中。

填充（Padding）可以满足行首对齐、量化块大小或 Tensor Core 的 tile 要求。假设一行逻辑上有 10 个 `float`，占 40 字节。如果紧挨着存，首行按 16 字节对齐时，下一行的起点会偏离 16 字节边界。每行末尾多预留 2 个 `float` 后，物理行步长（Stride）变为 48 字节。只要整个缓冲区的基址按 16 字节对齐，各行的起点就都满足 `float4` 的对齐要求。

一行的前 8 个元素可以用两次 `float4` 加载。余下两个元素可以单独窄读，跳过填充位。也可以在字节偏移 32 处用第三次 `float4` 把两个有效元素和两个填充值一起读入。若填充位参与计算，填充值要与运算匹配。求和填 `0`，最大值归约填负无穷，点积可以把两侧对应的填充位都置 `0`，使额外的乘积为 `0`。

### 4. Warp Shuffle 原语与参与掩码

**出处：** Yuan Lin、Vinod Grover，[《使用 CUDA 扭曲级别基本体》](https://developer.nvidia.cn/blog/using-cuda-warp-level-primitives/)，清单 1 至 5、「同步数据交换」和「活动掩码查询」；[CUDA Programming Guide: Warp Shuffle Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions)。

同一个 Warp 内的线程可以借共享内存交换数据。源线程先把寄存器里的值写入共享内存，读写双方在屏障会合，目标线程再把值读回自己的寄存器。这条路径需要一次写入、一次读取和同步，还要为交换留出一块共享内存。若单个 Block 使用的共享内存成为驻留瓶颈，也会影响 SM 的占用率。**Warp Shuffle** 可以直接从同一 Warp 的其他 lane 取得寄存器值，省去这块共享内存和相应的读写。

`__shfl_down_sync(mask, value, delta)` 以 `lane + delta` 为源 lane。当源编号在当前 `width` 划出的子组范围内，且源 lane 参与了这次调用时，当前 lane 会取到它的 `value`。下面的核函数以 `<<<1, 32>>>` 启动，输入有 32 项，默认 `width` 为 32。`gap` 依次取 `16、8、4、2、1`，经过 \(\log_2(32) = 5\) 轮树形归约后，由 lane 0 写出全部 32 项之和。

```cpp
__global__ void sum_one_warp(const float* input, float* out) {
    const unsigned lane = threadIdx.x;
    float partial = input[lane];
    for (unsigned gap = 16; gap != 0; gap >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, partial, gap);
        if (lane < gap) partial += other;
    }
    if (lane == 0) out[0] = partial;
}
```

第一轮 `gap = 16`，lane 0 加上 lane 16 的值，lane 1 加上 lane 17 的值，直到 lane 15 加上 lane 31 的值，得到 16 个局部和。第二轮 `gap = 8`，lane `0..7` 分别加上 lane `8..15` 的结果。后续每轮减半，最后一轮由 lane 0 加上 lane 1 的局部和。

全 Warp 都执行 `__shfl_down_sync`，`if (lane < gap)` 只限制哪些 lane 更新局部和。例如第一轮中 lane 16 虽然没有加法任务，仍要为 lane 0 提供源值。把这次 shuffle 放进 `if`，lane 16 会被排除在调用之外，违反参与约定，结果未定义。

**参与掩码与分支内广播**

第一个参数 `mask` 是 32 位无符号整数。第 \(i\) 位为 `1` 表示 lane \(i\) 在参与名单中。`0xffffffffu` 把 32 位全部置 `1`，`0x00000007u` 只选中 lane `0、1、2`。每个调用者的位必须在掩码中置 `1`，掩码内所有尚未退出的线程都必须用同一个掩码执行对应的 shuffle 调用。即便调用本身满足约定，读取未参与交换的源 lane，返回值依然未定义。

Volta 引入独立线程调度后，同一 Warp 内满足同一个条件的线程也可能在不同时间抵达分支中的某条指令。在分支里调用 `__activemask()`，拿到的是执行该指令时的活动 lane，可能漏掉还没到达的线程。若完整 Warp 的 32 个 lane 都会调用下面的设备函数，可以先在分支前用 `__ballot_sync(0xffffffffu, cond)` 收集条件为真的 lane，再让它们带着同一份掩码进入分支。这里从参与者中编号最小的 lane 广播一个值。

```cpp
__device__ float safe_branch_broadcast(float val, bool cond) {
    const unsigned active_mask = __ballot_sync(0xffffffffu, cond);
    if (cond) {
        // __ffs returns the 1-based position of the lowest set bit.
        const int leader_lane = __ffs(active_mask) - 1;
        return __shfl_sync(active_mask, val, leader_lane);
    }
    return 0.0f;
}
```

当且仅当 `cond` 为真时，线程才进入广播分支，此时至少有一位被置 `1`，`leader_lane` 一定在参与集合内。如果用部分掩码做归约，也要逐轮检查源 lane。例如掩码只包含 lane `0、1、2` 时，直接用 `delta = 2` 会让 lane 1 寻址未参与的 lane 3。掩码只规定参与线程，缺席位置的中性值要由算法处理。

**异或归约与 Warp 内 Softmax**

`__shfl_xor_sync(mask, value, offset)` 用按位异或 `lane ^ offset` 找到源 lane。`offset = 16` 时，lane 0 与 lane 16 互换值，lane 1 与 lane 17 互换值，以此类推，两边都可以用收到的值更新自己的局部结果。32 个 lane 全部参与时，按 `16、8、4、2、1` 做五轮蝶形归约，每个 lane 都得到整组的归约结果。下面以 `<<<1, 32>>>` 启动，用 32 个有限的输入得分演示一行 Softmax。第一次归约得到最大值，第二次归约得到减去最大值后的指数和，每个 lane 可以直接拿这两个量归一化自己的元素。

```cpp
__global__ void warp_softmax_32(const float* input, float* output) {
    const unsigned lane = threadIdx.x;
    const float x = input[lane];

    float max_val = x;
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
        max_val = fmaxf(max_val, __shfl_xor_sync(0xffffffffu, max_val, offset));
    }

    const float exp_x = expf(x - max_val);
    float sum_exp = exp_x;
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
        sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, offset);
    }

    output[lane] = exp_x / sum_exp;
}
```

**Shuffle 的同步范围**

CUDA 9.0 开始弃用旧版无后缀的 shuffle 函数。`_sync` 约束掩码中的线程在交换寄存器值时会合。共享内存通信需要另行建立读写顺序。同一 Warp 的读写双方可用 `__syncwarp(mask)`，同一 Block 内跨 Warp 协作可用 `__syncthreads()`。单独执行内存栅栏只为内存操作建立顺序，还需要确保读取方知道写入已经完成。

### 5. 共享内存与块内同步屏障

**出处**　Ken He 的[《CUDA 编程手册系列第二章：CUDA 编程模型概述》](https://developer.nvidia.cn/blog/cuda-model-intro-cn/)第 2.2 节「线程层次」与第 2.3 节「存储单元层次」、NVIDIA CUDA Programming Guide 的 [Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) 和[块内同步函数](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#thread-block-synchronization-functions)。

这段代码涉及三种可见范围。寄存器与本地内存（Local Memory）是线程私有的。寄存器位于 SM 上，本地内存则位于设备内存中，访问可能命中缓存。寄存器不够用时，编译器可能把一部分值溢出到本地内存。普通的 `__shared__` 变量由同一 Block 内的线程共享，生命周期与该 Block 绑定。全局内存（Global Memory）可以由多个核函数访问，分配的缓冲区在核函数返回后仍可保留。Warp Shuffle 能在一个 Warp 内交换寄存器值，若同一 Block 内的多个 Warp 要传递中间数据，可以借助共享内存。

当一批线程写入 `__shared__` 数组、另一批线程读取时，源码中的先后顺序只约束各线程自己的执行。读方所在的 Warp 可能在写方完成前就执行到读取指令。`__syncthreads()` 让同一 Block 中尚未退出的线程在同一处屏障会合，并使屏障前写入的数据在屏障后对参与线程可见。若把屏障放进条件分支，要保证仍在执行的线程都走过这个屏障，或者都绕过它。只有部分线程到达时，执行可能挂起。决定是否提前 `return` 时，还要检查数据依赖。没有输出任务的线程也可能负责搬入其他线程要读的数据。

下面以 `<<<1, 64>>>` 启动核函数。每轮由有有效输入的线程填充共享数组 `tile`，前 32 个线程各自对这批数据求和，最后写出 32 份相同的结果。这样可以把加载、读取和复用共享内存的三个阶段分开看。

```cpp
__global__ void stage_and_sum(const float* values, int count, float* out) {
    __shared__ float tile[64];
    const int tid = threadIdx.x;
    const bool has_output = tid < 32;
    float sum = 0.0f;

    for (int start = 0; start < count; start += 64) {
        const int left = count - start;
        const int tile_len = left < 64 ? left : 64;
        if (tid < tile_len) tile[tid] = values[start + tid];
        __syncthreads();

        if (has_output) {
            for (int j = 0; j < tile_len; ++j) sum += tile[j];
        }
        __syncthreads();
    }

    if (has_output) out[tid] = sum;
}
```

若输入 70 个 `1.0f`，第一轮由全部 64 个线程搬入前 64 项。第一处屏障等后 32 个线程写完 `tile[32..63]`，前 32 个线程才开始累加。第二处屏障等这一轮的读者全部读完，再让线程 0 到 5 在下一轮覆写 `tile[0..5]`。第二轮只读取这 6 项，最后写出 32 个 `70.0f`。

把输入换成 128 项，就能看清第二处屏障保护的跨 Warp 依赖。去掉它，线程 32 跳过求和后可以直接进入下一轮，把 `values[96]` 写入 `tile[32]`。此时线程 0 可能还在处理第一轮，需要从同一格读取 `values[32]`。下一轮开头的屏障已经晚了一步，因为覆写发生在它之前。这种「加载 → 屏障 → 计算 → 屏障」的顺序也用于分块矩阵乘（GEMM）和 FlashAttention 中反复使用同一片共享内存的阶段。

### 6. CUDA Stream 的队列顺序与跨核函数同步

**出处**　Mark Harris 的[《如何在 CUDA C/C++ 中实现数据传输的重叠》](https://developer.nvidia.cn/blog/how-overlap-data-transfers-cuda-cc/)「CUDA 流」一节、CUDA Programming Guide 的[异步执行](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)、CUDA Runtime API 的[拷贝与启动同步行为](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)和[默认流同步行为](https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html)。

主机端通过 `kernel<<<grid, block, shared_mem, stream>>>(...)` 启动核函数时，CPU 把任务提交到指定的 CUDA Stream（流），可以在 GPU 完成之前继续执行主机代码。普通核函数和内存拷贝在同一条流里按入队顺序执行。先入队的核函数完成写入后，后入队的核函数或拷贝才能读取结果，数据无论仍在 L2 缓存中还是已写回显存，都遵循这条顺序。

例如，在同一个主机线程中使用同一条默认流，先用 `cudaMemcpy` 把输入拷到设备，再启动 `increment`，最后用 `cudaMemcpy` 把结果拷回主机。CPU 可以在启动和读回之间调用 `do_independent_cpu_work()`，让这段主机工作与核函数执行重叠。读回按同一条流的顺序等待 `increment` 完成，等数据拷到主机内存后才返回。如果在启动后立刻调用 `cudaDeviceSynchronize()`，主机线程会提前等待设备，原本可以并行的 CPU 工作就得等到同步之后。

省略启动配置里的 `stream` 时，使用哪条默认流由编译模式决定。使用 `--default-stream per-thread` 时，每个主机线程各有一条默认流。两个线程即使都省略了 `stream`，提交的任务也会进入不同的流。传统默认流则由同一 CUDA 上下文中的主机线程共享，并且会与该上下文中的阻塞流隐式同步。显式创建时带有 `cudaStreamNonBlocking` 标志的流不受传统默认流的这条隐式同步规则约束。

如果生产者和消费者分别在两条独立的流上，主机端先提交生产操作并不能给消费者建立执行顺序。用 CUDA Event（事件）可以表达这条依赖。主机先在生产流中提交生产操作，再调用 `cudaEventRecord(ready, producer_stream)`。生产流执行到记录位置时，之前的工作已经完成。接着，主机向消费流提交 `cudaStreamWaitEvent(consumer_stream, ready, 0)`，再提交消费操作。排在等待命令之后的消费流任务要等事件完成才会执行，主机线程可以继续提交工作，其他流也可以执行不依赖这个事件的任务。

## 在线 Softmax 的分块重缩放

**出处**　NVIDIA 的「了解在线 Softmax」一节、Milakov 与 Gimelshein 的在线归一化论文，以及 PyTorch 团队的 Flash-Decoding 实现说明。[NVIDIA CUDA Tile](https://developer.nvidia.cn/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile/)、[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)、[Flash-Decoding](https://pytorch.org/blog/flash-decoding/)

设 \(s_i\) 是 \(N\) 个有效位置中第 \(i\) 个位置的注意力得分，\(\mathbf v_i\) 是对应的 Value 向量。Softmax 用整行得分算出每个位置的权重 \(p_i\)，注意力输出 \(\mathbf y\) 则是 Value 向量的加权和。

\[
\begin{aligned}
p_i &= \frac{e^{s_i}}{\sum_{j=1}^{N}e^{s_j}},\\
\mathbf y &= \sum_{i=1}^{N}p_i\mathbf v_i.
\end{aligned}
\]

直接计算 \(e^{s_i}\) 可能上溢。稳定的 Softmax 在取指数前，从每个得分中减去本行最大值 \(m = \max_j s_j\)，使指数的输入 \(s_i-m\) 最大为 \(0\)。分子、分母中的每一项都乘了相同的 \(e^{-m}\)，因此权重不变。下面用 \(l\) 表示指数和，用 \(\mathbf o\) 表示未归一化的加权向量和。

\[
\begin{aligned}
l &= \sum_{i=1}^{N}e^{s_i-m},\\
\mathbf o &= \sum_{i=1}^{N}e^{s_i-m}\mathbf v_i,\\
\mathbf y &= \frac{\mathbf o}{l}.
\end{aligned}
\]

直接按上式计算，要先求整行最大值，再遍历得分计算指数和与加权和。如果算子从 KV Cache 即时生成得分，而又没有保存整行得分，就可能为了第二遍计算而重读或重算。在线 Softmax（Online Softmax）在依次处理 KV 块时更新统计量，因此一趟遍历就能累计注意力输出，不必为了全局最大值再扫描之前的块。

**分块统计量的更新**

首个非空块用自己的最大值初始化三项统计量。设 \(S\) 是已经处理过的有效位置集合，读入下一个块之前，累计值满足以下关系。

\[
\begin{aligned}
m_{\mathrm{old}} &= \max_{i\in S}s_i,\\
l_{\mathrm{old}} &= \sum_{i\in S}e^{s_i-m_{\mathrm{old}}},\\
\mathbf o_{\mathrm{old}} &= \sum_{i\in S}e^{s_i-m_{\mathrm{old}}}\mathbf v_i.
\end{aligned}
\]

读入新块 \(B\) 后，取旧最大值和新块最大值中的较大者作为 \(m_{\mathrm{new}}\)。基准变了，历史位置的指数权重也要按同一个因子换算。对每个旧位置 \(i\in S\)，有

\[
e^{s_i-m_{\mathrm{new}}}
= e^{s_i-m_{\mathrm{old}}}\,e^{m_{\mathrm{old}}-m_{\mathrm{new}}}.
\]

所以只需将旧分母、旧分子同时乘以 \(\alpha=e^{m_{\mathrm{old}}-m_{\mathrm{new}}}\)，再加上新块的贡献。若最大值不变，\(\alpha=1\)。

\[
\begin{aligned}
m_{\mathrm{new}} &= \max\!\left(m_{\mathrm{old}},\max_{i\in B}s_i\right),\\
l_{\mathrm{new}} &= \alpha l_{\mathrm{old}}
    + \sum_{i\in B}e^{s_i-m_{\mathrm{new}}},\\
\mathbf o_{\mathrm{new}} &= \alpha\mathbf o_{\mathrm{old}}
    + \sum_{i\in B}e^{s_i-m_{\mathrm{new}}}\mathbf v_i.
\end{aligned}
\]

**两块数据的算例**

设 \(V\) 只有一列 \([10,20,30,40]^{\mathsf T}\)，向量和便退化为标量 \(o\)。第一块得分为 \([1,2]\)，对应值为 \([10,20]\)。第二块得分为 \([4,3]\)，对应值为 \([30,40]\)。表中小数保留四位。

| 计算阶段                      | 最大值 \(m\) | 分母 \(l\)                                | 未归一化分子 \(o\)                                |
| ----------------------------- | -----------: | ----------------------------------------- | ------------------------------------------------- |
| 算完第一块                    |        \(2\) | \(e^{-1}+1 \approx 1.3679\)               | \(10e^{-1}+20 \approx 23.6788\)                   |
| 旧统计量乘 \(e^{2-4}=e^{-2}\) |        \(4\) | \(e^{-3}+e^{-2} \approx 0.1851\)          | \(10e^{-3}+20e^{-2} \approx 3.2046\)              |
| 加上第二块贡献                |        \(4\) | \(e^{-3}+e^{-2}+1+e^{-1} \approx 1.5530\) | \(10e^{-3}+20e^{-2}+30+40e^{-1} \approx 47.9198\) |

全部累加完后，用未舍入的分子、分母计算 \(o/l \approx 30.8562\)。按实数运算，结果与整行先减去最大值 \(4\) 再直接计算完全相同。只保存单块的归一化输出 \(\tilde{\mathbf o}_b=\mathbf o_b/l_b\) 会丢掉 \(l_b\) 提供的权重规模。合并时需要用块最大值把各块的 \(l_b\) 换算到同一基准，才能确定每块在全局输出中占多少权重。

**独立分块的合并**

长上下文解码可以把 KV 序列切成多个分块，交给不同 Warp 或 Block 并行处理。Flash-Decoding 就沿 KV 序列做了分块并行。用这里的统计量表示，每个非空分块 \(c\) 产出 \((m_c,l_c,\mathbf o_c)\)，其中分子和分母均以本块最大值 \(m_c\) 为基准。合并时先求全局最大值 \(m\)，再将每块的分子、分母乘以对应的 \(w_c\)，换算到全局基准后分别求和，最后做一次归一化。

\[
\begin{aligned}
m &= \max_c m_c,\\
w_c &= e^{m_c-m},\\
l &= \sum_c w_c l_c,\\
\mathbf o &= \sum_c w_c\mathbf o_c,\\
\mathbf y &= \frac{\mathbf o}{l}.
\end{aligned}
\]

# 为 `kinetic` 补齐原生 96 维 CUDA 注意力算子：对齐权衡、越界同步与 SASS 零回归验证

在自回归推理（Decode）阶段，注意力计算属于典型的访存受限（Memory-Bound）操作：模型每步仅生成 1 个新 Token，却需要遍历完整的历史 KV Cache。若仅沿 `(Token, Head)` 维度并行，在 Batch 较小时 GPU 的计算单元与显存带宽会大量闲置。Rust 推理引擎 `kinetic` 的 CUDA 后端（`crates/kinetic-cuda/cuda/attention.cuh`）采用类 FlashDecoding 的两阶段分块架构，将长历史序列切分为 64-Token 分块并行归约以打满硬件吞吐。

本文以 PR #52 为 Phi-3 Mini 4K Instruct（`D = 3072`、`n_head = 32`、`HD = 96`）补齐原生 96 维 CUDA 注意力支持的改动为主线，完整拆解两阶段核函数的入口分派、原生对齐权衡、寄存器流水线、越界线程协同同步以及 `cubin` 级零回归核对。

以下代码摘自 [Kinetic 提交 `565ca74e`](https://github.com/Heironghuncheng/kinetic/commit/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e)。源码版权：Kinetic，Copyright 2026 Velocity，[Apache License 2.0](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/LICENSE)；见项目 [NOTICE](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/NOTICE)。

---

## 1. 两阶段分块流水线的整体架构

`kinetic` 的注意力算子每次调用负责单个 Transformer 层的计算，整体解耦为 Chunk 与 Combine 两个独立核函数。在 Chunk 阶段（`attn_chunk_impl`），历史序列按每 64 个 Token（`ATTN_CHUNK = 64`）切块并派发给不同 Warp 并行处理；每个 Warp 独立完成所属分块的局部注意力计算后，直接将未归一化的半成品三元组 \((m_c, l_c, \mathbf{o}_c)\) 写入中间显存缓冲 `a.partial`。由于同一 Block 内的 4 个 Warp 之间保持零通信，Chunk 核函数完全省去了 Shared Memory 开销与 `__syncthreads()` 块内同步。待全部分块落盘后，再由独立的 Combine 核函数（`attn_combine_impl`）启动 64 线程块读取 `a.partial`，借助共享内存缓存分块重缩放权重，将所有分块统一归约并叠加可选门控后写出最终输出。

在主机端，[Rust 发射代码](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/src/attention.rs#L635-L643) 依据 `hd == 96` 选择独立的 96 维入口，并按 \(\lceil 96/64 \rceil = 2\) 为 Combine 计算 Y 轴网格列数：

```rust
let (chunk, combine, combine_cols) = if hd == 96 {
    (
        &self.attn_chunk_96,
        &self.attn_combine_96,
        hd.div_ceil(COMBINE_THREADS),
    )
} else {
    (&self.attn_chunk, &self.attn_combine, hd / COMBINE_THREADS)
};
```

---

## 2. 96 维核函数入口的编译期分派

[`attention.cuh:354–382`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L354-L382) 定义了两套设备分派，并用同一个宏生成全部 Chunk 核函数入口：

```cpp
template <unsigned G, bool QK, bool QV>
__device__ __forceinline__ void attn_chunk_dispatch(const AttnArgs& a) {
    switch (a.head_dim) {
        case 64: attn_chunk_impl<2, 2 * WARP, G, QK, QV>(a); break;
        case 128: attn_chunk_impl<4, 4 * WARP, G, QK, QV>(a); break;
        case 256: attn_chunk_impl<8, 8 * WARP, G, QK, QV>(a); break;
        default: attn_chunk_impl<16, 16 * WARP, G, QK, QV>(a); break;
    }
}

template <unsigned G, bool QK, bool QV>
__device__ __forceinline__ void attn_chunk_96_dispatch(const AttnArgs& a) {
    attn_chunk_impl<4, 96, G, QK, QV>(a);
}

// grid (tokens * n_head / G, up to max_chunks / ATTN_WARPS), block
// 32 * ATTN_WARPS; G divides the query heads per KV head.
#define ATTN_CHUNK_KERNEL(NAME, G, DISPATCH)                                  \
    extern "C" __global__ void NAME(AttnArgs a) {                             \
        if (a.k_scale && a.v_scale) DISPATCH<G, true, true>(a);                \
        else if (a.k_scale) DISPATCH<G, true, false>(a);                       \
        else if (a.v_scale) DISPATCH<G, false, true>(a);                       \
        else DISPATCH<G, false, false>(a);                                     \
    }

ATTN_CHUNK_KERNEL(attn_chunk_1, 1, attn_chunk_dispatch)
ATTN_CHUNK_KERNEL(attn_chunk_2, 2, attn_chunk_dispatch)
ATTN_CHUNK_KERNEL(attn_chunk_96_1, 1, attn_chunk_96_dispatch)
ATTN_CHUNK_KERNEL(attn_chunk_96_2, 2, attn_chunk_96_dispatch)
```

旧分派仅覆盖 `64 / 128 / 256 / 512` 四种 2 的幂次头宽，直接传入 `96` 会落入按 `512` 维处理的 `default` 分支。新增的 `attn_chunk_96_dispatch` 直接将模板参数钉死为 `E = 4`（每 Lane 处理 4 列）与 `HD = 96`（实际头宽），由宏展开生成 `attn_chunk_96_1` 与 `attn_chunk_96_2` 两个独立入口。模板参数 `G` 表示一份 K/V 同时服务的 Q 头数；Phi-3 每个 KV 头仅对应 1 个 Q 头，实际走 `attn_chunk_96_1`，而 `attn_chunk_96_2` 为后续 GQA 变体保留了双头共享路径。

入口处通过 `AttnArgs` 中的两个缩放表指针一次性完成 KV 格式分派：指针为空代表 `f16`，非空代表 `q8_0`。

| K 格式 | V 格式 | 模板参数 `QK, QV` |
| :----- | :----- | :---------------- |
| `f16`  | `f16`  | `false, false`    |
| `q8_0` | `f16`  | `true, false`     |
| `f16`  | `q8_0` | `false, true`     |
| `q8_0` | `q8_0` | `true, true`      |

以 K 量化、V 不量化为例，入口直接分派到 `attn_chunk_impl<4, 96, 1, true, false>`。内层的 `AttnRow<4, true>` 与 `AttnRow<4, false>` 在编译期即已确定，热点循环内不再产生任何格式判断分支。

---

## 3. 分块阶段的四级硬件映射机制

Chunk 阶段通过 Grid、Block、Warp 与 Lane 四个硬件层级逐级切分张量计算。其中 Grid 采用二维布局以同时展开头维度与历史长度维度，每个 Block 采用一维 128 线程布局（`ATTN_WARPS = 4`、`WARP = 32`），`threadIdx.y` 恒为 0：

| 硬件层级      | 对应坐标 / 参数    | 负责的数据维度         | 切分逻辑与职责                                                                                                       |
| :------------ | :----------------- | :--------------------- | :------------------------------------------------------------------------------------------------------------------- |
| **Grid X 轴** | `blockIdx.x`       | 新词 `t` + Q 头组 `h0` | `t = blockIdx.x / blocks`，`h0 = blockIdx.x % blocks * G`。GQA 模式下单 Block 服务 `G` 个 Q 头；MHA 模式下 `G = 1`。 |
| **Grid Y 轴** | `blockIdx.y`       | 历史序列大段           | 单 Block 含 4 个 Warp，每轮协同覆盖 \(4 \times 64 = 256\) 个历史 Token。                                             |
| **Warp**      | `threadIdx.x / 32` | 单个 64-Token 分块     | 与 `blockIdx.y` 共同计算局部块号 `c`，通过 Grid-Stride 循环处理 `[lo, hi)`。                                         |
| **Lane**      | `threadIdx.x % 32` | 头内特征列（`HD`）     | 沿头维度横向切片，每个有效 Lane 固定负责 `E = 4` 列。                                                                |

### 显存驱动的位置边界控制

[`attn_chunk_impl`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L342-L352) 在入口完成坐标解码、安全校验与历史分块派发：

```cpp
template <unsigned E, unsigned HD, unsigned G, bool QK, bool QV>
__device__ __forceinline__ void attn_chunk_impl(const AttnArgs& a) {
    const unsigned blocks = a.n_head / G;
    const unsigned t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * G;
    const unsigned pos = a.batch[0] + t;
    if (!attn_fits(a, pos)) return;
    const unsigned first = attn_start(a, pos) / ATTN_CHUNK, last = pos / ATTN_CHUNK;
    for (unsigned c = blockIdx.y * ATTN_WARPS + threadIdx.x / WARP; first + c <= last;
         c += gridDim.y * ATTN_WARPS)
        attn_chunk_one<E, HD, G, QK, QV>(a, t, h0, c);
}
```

当前批次的全局起始位置存放在显存指针 `a.batch[0]` 而非主机标量参数中，旨在原生兼容 **CUDA Graph**：Decode 每步只需在显存中递增 `a.batch[0]` 即可重放计算图，省去 CPU 修改核函数参数或重录图的开销。正因只有 GPU 读出 `a.batch[0]` 后才能获知真实位置 `pos`，核函数入口必须设置 `attn_fits(a, pos)` 安全护栏，同时防止读取超出 KV Cache 最大容量或写入超出 `a.partial` 预留槽位上限 `a.max_chunks`。

随后，`attn_start(a, pos)` 划定当前词最早可见的历史起点（全注意力为 `0`，滑动窗口注意力为窗口左边界），`pos + 1` 则严格界定因果掩码右边界。外层循环刻意以从 0 开始计数的相对块偏移 `c`（全局块号为 `first + c`）传入 `attn_chunk_one`，确保即便滑动窗口导致 `first` 大于 0 时，写入 `a.partial` 依然紧贴第 0 号槽连续排布。当分块总数超过 Y 轴总 Warp 数（`gridDim.y * ATTN_WARPS`）时，各 Warp 通过网格跨步循环按固定步长认领后续分块，使核函数能够以固定网格尺寸适配任意上下文长度。

---

## 4. 原生 96 维布局的对齐与带宽权衡

单个 Warp 的默认列处理容量为 \(E \times \mathrm{WARP} = 4 \times 32 = 128\)。面对 `HD = 96`，架构上面临三种选择：改为 `E = 3` 填满 32 个 Lane、将 KV Cache 补零 Padding 至 128 维复用旧路径，或保留原生 96 维与 `E = 4` 并采用“24 有效 Lane 干活 + 8 尾部 Lane 陪跑”策略。审视 [`attention.cuh:104–140`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L104-L140) 中的 `AttnRow` 加载实现，即可看清最终选型的底层依据：

```cpp
template <unsigned E, bool Q8>
struct AttnRow {
    __half2 h[E / 2];

    __device__ __forceinline__ void load(const void* cache, const __half*, size_t at) {
        const __half2* p = reinterpret_cast<const __half2*>(static_cast<const __half*>(cache) + at);
#pragma unroll
        for (unsigned e = 0; e < E / 2; ++e) h[e] = p[e];
    }

    __device__ __forceinline__ float2 pair(unsigned e) const { return __half22float2(h[e]); }
};

template <unsigned E>
struct AttnRow<E, true> {
    unsigned w[(E + 3) / 4];
    float d;

    __device__ __forceinline__ void load(const void* cache, const __half* scale, size_t at) {
        const int8_t* p = static_cast<const int8_t*>(cache) + at;
        if constexpr (E == 2) {
            w[0] = *reinterpret_cast<const unsigned short*>(p);
        } else if constexpr (E == 4) {
            w[0] = *reinterpret_cast<const unsigned*>(p);
        } else {
            const uint2 x = *reinterpret_cast<const uint2*>(p);
            w[0] = x.x;
            w[1] = x.y;
        }
        d = __half2float(scale[at / 32]);
    }

    __device__ __forceinline__ float2 pair(unsigned e) const {
        const unsigned word = w[e / 2] >> (16 * (e % 2));
        return make_float2(d * static_cast<int8_t>(word), d * static_cast<int8_t>(word >> 8));
    }
};
```

### 内存对齐约束下的步长选择

`AttnRow::load` 对底层显存布局提出了两项硬约束：`f16` 路径按 `__half` 偏移 `at` 后以 4 字节 `__half2` 成对读取；`q8_0` 路径按 `int8_t` 偏移 `at` 后在 `E == 4` 时以单个 32 位 `unsigned` 一次读取 4 个量化字节，且每个 Lane 仅查一次 `scale[at / 32]`。由于 `at = attn_slot(a, p) * kv_dim + kvh * 96 + lane * E` 的前两项恒为 96 的倍数，`E = 3` 会同时破坏内存对齐与量化块边界：

| KV 量化格式 | 每 Lane 3 列（`E = 3`）                                                                                                             | 每 Lane 4 列（`E = 4`）                                                                                     |
| :---------- | :---------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| **`f16`**   | 字节偏移 `0, 6, 12, 18...`，`lane 1` 破坏 `__half2` 4B 对齐，且 3 元素不成对                                                        | 字节偏移 `0, 8, 16, 24...`，每组对齐读取两对 `__half2`                                                      |
| **`q8_0`**  | 字节偏移 `0, 3, 6, 9...`，无法对齐读 32 位字；`lane 10` 负责 `30..32` 列，**横跨两个 32 元素量化块**，`scale[at / 32]` 单次查表失效 | 字节偏移 `0, 4, 8, 12...`，对齐读单个 32 位字；`lane 7` 读 `28..31`、`lane 8` 读 `32..35`，**绝不跨量化块** |

### 显存带宽视角下的填充评估

GPU 全局内存事务以 32 字节 Sector 为最小粒度，原生 96 维的值缓冲行步长本身就是 32 字节的整数倍，连续行天然保持对齐。将 KV Cache 填充至 128 维换不来任何对齐收益，反而会使两种格式的存储与单步搬运量同时膨胀为原来的 \(4/3\)（固定显存预算下最大上下文容量缩水至 \(3/4\)），还需额外初始化填充列的 K 值与新增 `q8_0` 块的缩放因子：

| 单 Token 单 KV 头存储 |                      原生 96 维 |                     填充 128 维 |
| :-------------------- | ------------------------------: | ------------------------------: |
| **`f16` 数据**        | `192 B`（覆盖 6 个 32B sector） | `256 B`（覆盖 8 个 32B sector） |
| **`q8_0` 量化值**     |  `96 B`（覆盖 3 个 32B sector） | `128 B`（覆盖 4 个 32B sector） |
| **`q8_0` 缩放表**     |                `3` 项，共 `6 B` |                `4` 项，共 `8 B` |
| **`q8_0` 合计**       |                         `102 B` |                         `136 B` |

从微架构与 Roofline 视角看，原生 96 维加载时 `lane 0..23` 地址严格连续且不触发尾部 Lane 的访存发射，精确命中 6 个或 3 个 Sector，有效带宽利用率达到 100%，相比填充方案直接削减 25% 的 HBM 数据搬运量；而在访存受限的 Decode 阶段，8 个陪跑 Lane 闲置的少量算力完全被访存延迟掩盖。若试图让尾部 8 个 Lane 跨行分担另一行历史，又会破坏全 Warp 归约结构。综合显存容量、对齐与量化边界，原生 `E = 4, HD = 96` 是最优解（本文未额外实测填充版本的端到端速度）。

---

## 5. 单块注意力的寄存器流水线实现

### 有效线程的编译期筛选逻辑

进入 [`attn_chunk_one:217–244`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L217-L244) 后，PR #52 的核心改动落在 `active` 标记以及 `if constexpr (HD != E * WARP)` 保护分支上：

```cpp
template <unsigned E, unsigned HD, unsigned G, bool QK, bool QV>
__device__ __forceinline__ void attn_chunk_one(const AttnArgs& a, unsigned t, unsigned h0, unsigned c) {
    constexpr unsigned S = ATTN_STREAMS;
    const unsigned kvh = h0 / (a.n_head / a.n_head_kv);
    const unsigned pos = a.batch[0] + t;
    const unsigned start = attn_start(a, pos);
    const unsigned chunk = start / ATTN_CHUNK + c;
    const unsigned lo = max(chunk * ATTN_CHUNK, start), hi = min(chunk * ATTN_CHUNK + ATTN_CHUNK, pos + 1);

    const unsigned lane = threadIdx.x % WARP;
    const bool active = lane * E < HD;
    const unsigned kv_dim = a.n_head_kv * HD;
    float q[G][E], acc[S][G][E], m[S][G], l[S][G];
#pragma unroll
    for (unsigned g = 0; g < G; ++g) {
        const float* qp = HD == E * WARP || active
                              ? a.q + t * a.q_stride + (h0 + g) * a.q_head_stride + lane * E
                              : nullptr;
#pragma unroll
        for (unsigned e = 0; e < E; ++e) {
            if constexpr (HD != E * WARP) {
                if (!active) {
                    q[g][e] = 0.0f;
                    continue;
                }
            }
            q[g][e] = qp[e];
        }
```

当 `HD = 96` 时，`if constexpr (96 != 128)` 在编译期生效，32 个 Lane 按 `lane * E < HD` 切分为两组：`lane 0..23`（`active = true`）各自读取 4 列（头内起点依次为 `0, 4, 8, ..., 92`），`lane 24..31`（`active = false`）将 `qp` 置为 `nullptr` 并向寄存器 `q[g][e]` 填入 `0.0f`。原有 `64 / 128 / 256 / 512` 维全部满足 `HD == E * WARP`，这段尾部检查在编译期直接被裁剪。96 维的 Warp 分工如下：

| Lane 编号  | 负责的头内列   | 显存读写行为 | `warp_sum` 规约角色 |
| :--------- | :------------- | :----------- | :------------------ |
| `0`        | `0–3`          | 正常读写     | 正常参与            |
| `1 .. 22`  | `4–7 .. 88–91` | 正常读写     | 正常参与            |
| `23`       | `92–95`        | 正常读写     | 正常参与            |
| `24 .. 31` | 无             | 不读、不写   | 携带 `0.0f` 参与    |

与此同时，每个线程在寄存器内初始化 `S = ATTN_STREAMS = 4`（单 Warp 内四路交错预取的位置数，而非 CUDA Stream）套独立的 Online Softmax 状态 `m[S][G]`、`l[S][G]` 与 `acc[S][G][E]`。这三个数组共有 \(S \times G \times (2 + E) = 24G\) 个 `float` 状态量，实际寄存器数还取决于编译器分配和其他变量。增大 `S` 会增加同时维护的状态，因此 `S = 4` 是指令级并行与寄存器占用之间的工程权衡。

### 四路交错预取的零初始化防线

[`attn_chunk_one:253–270`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L253-L270) 对 K/V 采用相同的 Lane 拦截，并以步长 `S = 4` 预取历史位置以隐藏访存延迟：

```cpp
    const size_t col = static_cast<size_t>(kvh) * HD + lane * E;
    for (unsigned p0 = lo; p0 < hi; p0 += S) {
        AttnRow<E, QK> kh[S];
        AttnRow<E, QV> vh[S];
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
            if constexpr (HD != E * WARP) {
                if (!active) {
                    kh[w] = {};
                    vh[w] = {};
                    continue;
                }
            }
            const unsigned p = p0 + w < hi ? p0 + w : lo;
            const size_t at = static_cast<size_t>(attn_slot(a, p)) * kv_dim + col;
            kh[w].load(a.k_cache, a.k_scale, at);
            vh[w].load(a.v_cache, a.v_scale, at);
        }
```

当末尾分块不足 4 个位置时，加载阶段通过 `p0 + w < hi ? p0 + w : lo` 将越界支路重定向到合法起点 `lo` 做无分支安全加载，替补读入的数据会在 Softmax 更新阶段被精准丢弃。此处的 `kh[w] = {}; vh[w] = {};` 同样不可或缺：在 `q8_0` 路径中若不显式零初始化，未赋值的缩放因子 `d` 可能残留 `NaN`，即便 `q` 已经清零，IEEE 754 语义下 `0.0f * NaN` 依然得到 `NaN`，进而在后续点积中污染整个 Warp 的归约结果。

### 全 Warp 蝶形归约的陪跑机制

[`attention.cuh:271–289`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L271-L289) 用 `fmaf` 累积每个 Lane 的局部点积，再通过 [`common.cuh:73–77`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/common.cuh#L73-L77) 的 `warp_sum` 完成全 Warp 求和并乘以缩放系数 `a.scale`：

```cpp
        float s[S][G];
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
#pragma unroll
            for (unsigned g = 0; g < G; ++g) {
                float d = 0.0f;
#pragma unroll
                for (unsigned e = 0; e < E / 2; ++e) {
                    const float2 k = kh[w].pair(e);
                    d = fmaf(q[g][2 * e], k.x, d);
                    d = fmaf(q[g][2 * e + 1], k.y, d);
                }
                s[w][g] = d;
            }
        }
#pragma unroll
        for (unsigned w = 0; w < S; ++w)
#pragma unroll
            for (unsigned g = 0; g < G; ++g) s[w][g] = warp_sum(s[w][g]) * a.scale;
```

```cpp
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}
```

这正是 `lane 24..31` 绝不能在函数开头提前 `return` 的原因：`warp_sum` 使用 `FULL_MASK = 0xffffffffu`，要求 32 个 Lane 全员汇聚。首轮 `o = 16` 时，`lane 8` 会直接读取 `8 ^ 16 = 24` 号 Lane 的值；后 8 个 Lane 必须携带 `0.0f` 全程陪跑，保证源 Lane 在场且不改变点积总和。五轮蝶形归约后，全 Warp 拿到一致的注意力分数 `s[w][g]`。

### 寄存器级在线 Softmax 的融合写回

随后 [`attention.cuh:291–307`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L291-L307) 在本地寄存器内更新 Online Softmax，并在遇到 `p0 + w >= hi` 时直接 `break` 截断，避免预取阶段替补加载的 `lo` 被重复计入：

```cpp
        for (unsigned w = 0; w < S; ++w) {
            if (p0 + w >= hi) break;
#pragma unroll
            for (unsigned g = 0; g < G; ++g) {
                const float m_new = fmaxf(m[w][g], s[w][g]);
                const float keep = expf(m[w][g] - m_new), wt = expf(s[w][g] - m_new);
                l[w][g] = fmaf(l[w][g], keep, wt);
#pragma unroll
                for (unsigned e = 0; e < E / 2; ++e) {
                    const float2 v = vh[w].pair(e);
                    acc[w][g][2 * e] = fmaf(acc[w][g][2 * e], keep, wt * v.x);
                    acc[w][g][2 * e + 1] = fmaf(acc[w][g][2 * e + 1], keep, wt * v.y);
                }
                m[w][g] = m_new;
            }
        }
    }
```

直到整个 `p0` 循环结束、不再需要全 Warp 通信，[`attention.cuh:309–335`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L309-L335) 才放行尾部 Lane 返回，由有效 Lane 合并四路结果并写回 `a.partial`：

```cpp
    if constexpr (HD != E * WARP) {
        if (!active) return;
    }
#pragma unroll
    for (unsigned g = 0; g < G; ++g) {
        float mx = m[0][g];
#pragma unroll
        for (unsigned w = 1; w < S; ++w) mx = fmaxf(mx, m[w][g]);
        const size_t th = static_cast<size_t>(t) * a.n_head + h0 + g;
        float* out = a.partial + (th * a.max_chunks + c) * (HD + 2);
        float o[E] = {}, sum = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
            if (m[w][g] == -CUDART_INF_F) continue;
            const float f = expf(m[w][g] - mx);
            sum = fmaf(l[w][g], f, sum);
#pragma unroll
            for (unsigned e = 0; e < E; ++e) o[e] = fmaf(acc[w][g][e], f, o[e]);
        }
#pragma unroll
        for (unsigned e = 0; e < E; ++e) out[2 + lane * E + e] = o[e];
        if (lane == 0) {
            out[0] = mx;
            out[1] = sum;
        }
    }
}
```

这里的 `if (!active) return;` 只是从内联函数 `attn_chunk_one` 局部返回，跳过了本块的统计合并与越界写回；回到外层 `attn_chunk_impl` 的 `for (c ...)` 循环后，32 个 Lane 会重新汇合进入下一个 chunk。有效 Lane 写出的每条记录步长为 \(\mathrm{HD} + 2 = 98\)：`lane 0` 写入前两槽 `mx` 与 `sum`，24 个有效 Lane 各写 4 列填满后 96 槽。同时，四路合一中的 `if (m[w][g] == -CUDART_INF_F) continue;` 在序列不足 4 个 Token 时跳过未更新的空支路，从根源上阻断 `(-inf) - (-inf)` 触发 `NaN` 的风险。

---

## 6. 合并阶段的分块重缩放与越界同步

[`attention.cuh:390–446`](https://github.com/Heironghuncheng/kinetic/blob/565ca74e7f2aa2ea22fa369315f6bdaad723fe5e/crates/kinetic-cuda/cuda/attention.cuh#L390-L446) 合并同一个 query 和 Q 头的全部 chunk，由每个有效线程写出最终输出的 1 列。PR #52 引入模板参数 `TAIL`、`if (!TAIL || i < hd)` 拦截、末尾的 `if constexpr (TAIL)` 返回以及独立的 `attn_combine_96` 入口：

```cpp
template <bool TAIL>
__device__ __forceinline__ void attn_combine_impl(const AttnArgs& a) {
    constexpr unsigned T = ATTN_COMBINE_THREADS;
    __shared__ float weights[T], sums[T], maxes[T / WARP];
    const unsigned th = blockIdx.x, t = th / a.n_head, h = th % a.n_head;
    const unsigned hd = a.head_dim, i = blockIdx.y * T + threadIdx.x;
    const unsigned pos = a.batch[0] + t;
    if (!attn_fits(a, pos)) return;
    const unsigned first = attn_start(a, pos) / ATTN_CHUNK;
    const unsigned chunks = pos / ATTN_CHUNK - first + 1;
    const float* p = a.partial + static_cast<size_t>(th) * a.max_chunks * (hd + 2);

    float mx = -CUDART_INF_F;
    for (unsigned c = threadIdx.x; c < chunks; c += T) mx = fmaxf(mx, p[c * (hd + 2)]);
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(FULL_MASK, mx, o));
    if (threadIdx.x % WARP == 0) maxes[threadIdx.x / WARP] = mx;
    __syncthreads();
#pragma unroll
    for (unsigned w = 0; w < T / WARP; ++w) mx = fmaxf(mx, maxes[w]);

    float sum = 0.0f, o = 0.0f;
    for (unsigned c0 = 0; c0 < chunks; c0 += T) {
        if (c0 + threadIdx.x < chunks) {
            const float* part = p + (c0 + threadIdx.x) * (hd + 2);
            weights[threadIdx.x] = expf(part[0] - mx);
            sums[threadIdx.x] = part[1];
        }
        __syncthreads();
        if (!TAIL || i < hd) {
            const unsigned n = min(T, chunks - c0);
            const float* values = p + c0 * (hd + 2) + 2 + i;
#pragma unroll 16
            for (unsigned c = 0; c < n; ++c) {
                sum = fmaf(sums[c], weights[c], sum);
                o = fmaf(values[c * (hd + 2)], weights[c], o);
            }
        }
        __syncthreads();
    }
    if constexpr (TAIL) {
        if (i >= hd) return;
    }
    o /= sum;
    const float gate = a.interleaved_gate
                           ? a.q[t * a.q_stride + h * a.q_head_stride + hd + i]
                           : a.head_gate ? a.head_gate[t * a.n_head + h] : CUDART_INF_F;
    a.out.put(static_cast<size_t>(t) * a.n_head * hd + h * hd + i, o * sigmoid(gate));
}

extern "C" __global__ void attn_combine(AttnArgs a) {
    attn_combine_impl<false>(a);
}

extern "C" __global__ void attn_combine_96(AttnArgs a) {
    attn_combine_impl<true>(a);
}
```

### 越界尾部线程的协作分工

每个 Combine 线程块固定启动 `T = 64` 个线程（2 个 Warp），列号为 `i = blockIdx.y * 64 + threadIdx.x`。96 维启动两列网格（`grid.y = 2`），线程分工如下：

| 网格列（`blockIdx.y`） | 线程（`threadIdx.x`） | 对应输出列 `i` | 执行行为                                                   |
| :--------------------- | :-------------------- | :------------- | :--------------------------------------------------------- |
| `0`                    | `0..63`               | `0..63`        | 全员有效，正常搬运统计、累加并写回输出                     |
| `1`                    | `0..31`               | `64..95`       | 有效尾部，正常搬运统计、累加并写回输出                     |
| `1`                    | `32..63`              | `96..127`      | **越界尾部**，全程参与同步与统计搬运，跳过列读写，最终退场 |

与 Chunk 阶段尾部 Lane 仅填零陪跑不同，Combine 阶段的这 32 个越界线程在前两步承担着不可缺少的元数据搬运任务。在全局最大值规约阶段，64 个线程按步长 `64` 扫描所有 chunk 的 `part[0]`，经 Warp 内 shuffle 写入共享内存 `maxes`；当总分块数超过 32（上下文长度超过 2048 个 Token）时，第 `32..63` 号 chunk 的最大值正是依靠越界线程读出的。在随后的分批搬运阶段，外层循环每轮最多处理 64 个 chunk，判断条件 `c0 + threadIdx.x < chunks` 依据的是块内编号 `threadIdx.x` 而非输出列号 `i`——例如第 33 个 chunk 存在时，必须由 `threadIdx.x = 32`（即 `i = 96`）将其 `expf(part[0] - mx)` 与 `part[1]` 搬入共享内存 `weights[]` 与 `sums[]`，供全块有效线程复用。

### 三重同步屏障的防死锁设计

这 32 个越界线程绝不能提前退出，否则块内三处 `__syncthreads()` 会直接死锁。第一处屏障位于 Warp 最大值写入 `maxes` 之后，确保两 Warp 合成全块一致的全局最大值 `mx`。第二处屏障位于共享内存 `weights[]` 与 `sums[]` 填充完毕之后，保证批次元数据对所有有效线程可见。紧接着，`if (!TAIL || i < hd)` 精准拦住越界线程，仅放行有效列计算 `values` 地址并累加 \(w_c l_c\) 与 \(w_c (\mathbf{o}_c)_i\)。循环末尾的第三处屏障同样不可或缺，它防止跳过累加循环的越界线程抢先冲入下一轮迭代，覆写有效线程仍在读取的共享内存。

所有循环与屏障结束后，越界线程才在 `if (i >= hd) return;` 安全退场；有效线程完成 `o /= sum`、应用可选交错门控或头级门控并写回 `a.out`。由于 Chunk 阶段写出的 \(\mathbf{o}_c\) 为未归一化的局部指数加权和 \(\sum_{j \in c} e^{s_j - m_c}\mathbf{v}_j\)，Combine 阶段以权重 \(w_c = e^{m_c - M}\) 汇总 \(L = \sum_c w_c l_c\) 后再执行唯一一次除法 \(\mathbf{O} = \frac{1}{L}\sum_c w_c \mathbf{o}_c\)，在数学上严格等价于全局 Softmax。旧入口 `attn_combine` 实例化 `TAIL = false`，编译期自动将内层条件化简为恒真并裁掉尾部返回；`attn_combine_96` 实例化 `TAIL = true` 并动态读取 `hd`，逻辑上可直接扩展至任意非 64 倍数的头宽。

---

## 7. 内核入口隔离的二进制零回归核对

### 独立全局入口的编译器调度隔离

CUDA 编译器后端（`ptxas`）以 `__global__` 入口为单位进行物理寄存器分配与指令调度。如果直接往旧的 `attn_chunk_1/2` 里塞入 `case 96:`，或在 `attn_combine` 中混入 `i < hd` 分支，即使旧模型运行时永不走入这些路径，控制流变化仍可能促使编译器重排指令或抬高单线程物理寄存器占用，进而压低 SM 上的 Warp 并发驻留数（Occupancy），导致 `64 / 128 / 256 / 512` 维模型出现隐蔽的性能回退。

PR #52 采用**设备模板复用配合全局入口隔离**方案彻底规避该风险：原入口 `attn_chunk_1/2` 仅实例化 `HD = 64, 128, 256, 512`（恒满足 `HD == E * 32`），`attn_combine` 实例化 `TAIL = false`，编译期自动裁掉全部 96 维分支；同时新增三个独立入口 `attn_chunk_96_1`、`attn_chunk_96_2`（`E = 4, HD = 96`）与 `attn_combine_96`（`TAIL = true`），专供 96 维路径独立编译与调度。

### 原生二进制层面的逐字节核对

源码里的 `if constexpr` 只能保证旧路径语义不变，模板重构本身仍可能微妙影响内联、寄存器分配或调度结果。要给出零回归的硬证据，需用相同 CUDA 工具链、目标架构和编译选项构建 PR 前后的原生 `cubin`，通过 [CUDA Binary Utilities：`cuobjdump`](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#cuobjdump) 导出 SASS 反汇编与资源报告：

```sh
cuobjdump -sass before.cubin > before.sass
cuobjdump -sass after.cubin > after.sass
cuobjdump -res-usage before.cubin > before.resources
cuobjdump -res-usage after.cubin > after.resources
```

核对时按 `__global__` 函数符号逐一配对（设备模板会被内联进入口函数，不应假定 `128` 维等分支存在独立符号）：确认逐字节一致需直接比对 `-sass` 输出中的十六进制机器码编码，核查寄存器、共享内存与栈开销则以 `-res-usage` 报告为准，而非肉眼估算反汇编中的寄存器编号。

在 CUDA 13.5.37 的 `sm_120`（RTX 5070 Ti Laptop）构建产物上逐函数对比改动前后的原生 `cubin`，**原有全部 528 个 CUDA 函数的 SASS 指令与十六进制机器码编码逐字节完全一致**，产物中新增符号恰好为上述三个 96 维入口。配合真实模型回归验证——Phi-3 与 128 维对照模型 LFM3 在批处理、单 Token 解码、rollback 回滚与 prompt 切分路径下均实现 `f32::to_bits` 逐位一致，且 `f16` 与 `q8_0` 交叉组合而成的四种 KV Cache 配置输出完全一致——在确保既有代码绝对零回归的前提下，完整打通了 Phi-3 Mini 的原生 96 维 CUDA 推理。

# Phi-3 Q4_K_M 端到端推理与 CUDA 内核实测

在完成 96 维原生注意力算子的二进制零回归核对后，本文进一步在真实硬件与端到端服务链路下验证 Phi-3 Mini 4K Instruct（Q4_K_M）的推理表现，并借助 Nsight Systems 与 Nsight Compute 对 `attn_chunk_96_1` 的启动开销、Warp 规模权衡及硬件计数器特征展开实测分析。

---

## 1. 实测平台的基线配置

本次评测基于 Kinetic 的 96 维注意力 CUDA 路径（PR #52），待测模型为 **Phi-3 Mini 4K Instruct（Q4_K_M）**，测试硬件为一台配备 **Intel Core Ultra 9 275HX** 与 **RTX 5070 Ti Laptop GPU（GB205，46 SM，12 GiB 显存）** 的 Windows 笔记本。对比 CUDA `f16/f16` 与 `q8_0/q8_0` 时，模型权重保持完全一致，仅切换 KV Cache 的存储精度；CPU 后端则统一使用 12 线程作为跨后端参照。

服务侧压测全部锁定单并发、4096 上下文窗口与 128 Token 贪心生成，并关闭 RAD-1、Warm Start、Zero Wait 与 Convoy 等额外特性以减少变量干扰，仅在 CUDA 端保留默认的 Torque（CUDA Graph）加速来贴近真实推理场景。计时指标严格拆分为两项：客户端发出 HTTP 请求到收到首个非空 SSE 文本事件的耗时记为 **TTFT（首字延迟）**，剥离首字等待后按 \(\frac{127}{t_{\text{last}} - t_{\text{first}}}\) 计算的生成速率记为 **Decode 吞吐**，其中 \(t_{\text{first}}\) 和 \(t_{\text{last}}\) 是首个和末个非空 SSE 文本事件的接收时间（单位：秒）。

---

## 2. 分阶段采样的实测流程

为了同时拿到可信的端到端延迟、准确的显存占用以及算子级的硬件瓶颈定位，整个测试按“服务压测 → 宏观测时 → 调优对照 → 微观计数器体检”四个环节依次推进。

### 端到端服务的防缓存压测

构建发布版本并通过一次 CLI 冒烟测试确认推理链路正常后，压测脚本依次为 CPU、CUDA `f16/f16` 与 CUDA `q8_0/q8_0` 拉起独立的本地 `kinetic serve` 进程。试跑阶段我们发现，即便显式关闭 Warm Start，服务端日志里依然命中了 512 个缓存 Token；因此在正式采样前，脚本会先调用 `/tokenize` 为每轮构造**起始 Token 互不相同、但总长度严格对齐（582 或 2,202 Token）**的测试文本，借此彻底规避前缀复用。

服务就绪后，每组配置先对短、长两条输入各做 1 次不计入统计的预热，再执行 5 轮正式采样。为了避免笔记本 GPU 随温度升高降频让排在后面的输入吃亏，五轮请求按「短 → 长」与「长 → 短」交替提交，三组配置严格复现同一序列。客户端使用单调时钟记录请求发出、首个非空 SSE 事件与末个非空事件的时间戳，并在每轮结束后校验服务端返回字段，必须同时满足 `cache_n == 0`、输入长度精确匹配且输出恰好为 128 Token，任一项异常即中止排查。针对 CUDA 服务，脚本还会在请求结束后按服务进程 PID 查询 WDDM `DedicatedUsage`，避免将系统或其他程序的显存占用误算进来。

### 核函数级别的追踪剖析

进入算子级分析后，测试切回 eager 模式 CLI 并关闭 CUDA Graph（Torque），确保主机侧下发的每一次 CUDA 启动都能逐条观测。该阶段固定输入约 2.2K Token 并生成 16 个 Token，通过 Nsight Systems 仅开启 CUDA trace 与设备显存分配事件，关闭 CPU 采样与上下文切换以压低剖析开销。

拿到追踪数据库后，解析脚本根据同一进程内的 `correlationId` 将 GPU Kernel 执行记录与主机侧 `cuLaunchKernel` 调用一一配对，再按 launch 网格形状将同名算子拆分归类：基线 `attn_chunk_96_1` 在 16-query Prefill 阶段对应 `grid.x = 512`，在单 query Decode 阶段对应 `grid.x = 32`；由于第 1 个 Token 由 Prefill 直接产出，后续 15 步解码各经过 32 层，Decode 组严格对应 \(15 \times 32 = 480\) 次启动。同时，脚本沿时间轴累加所有设备 `alloc/free` 事件求得纯 CUDA 分配峰值，与请求结束时的 WDDM 读数分开统计。

### 线程块调优的对照采集

验证缩小线程块能否提速时，实验在隔离源码副本中编译了 2 Warp 版本——仅将 `attn_chunk_96_1` 从每块 4 Warp（128 线程、`grid.y = 16`）调整为 2 Warp（64 线程、`grid.y = 32`），单个 chunk 覆盖的 64 个位置、Warp 内归约顺序以及 `combine` 核函数保持不变。测速前先跑完 CUDA 集成测试，并复跑原版留存的推理记录，确认 `f16/f16` 与 `q8_0/q8_0` 两种路径下生成的 128 个 Token ID 与原版完全一致。

随后的性能对照覆盖了不挂 Profiler 的服务压测与 eager 模式 Nsight Systems 采集，两者均按「4 Warp → 2 Warp → 2 Warp → 4 Warp」的 A/B/B/A 对称顺序交错运行，以确认差异在颠倒顺序后依然可复现。此外，脚本直接通过 CUDA Driver API 读取两版编译产物的每线程寄存器用量与每 SM 最大驻留 Block 数，并换算为实际理论 Warp 驻留上限。最后，依据 Nsight Systems 定位到的启动序号，使用 Nsight Compute 对两版配置分别定点采样第 4,416 次启动（末次 16-query Prefill）与第 4,417 次启动（首次单 query Decode），在相同上下文水位下抓取硬件吞吐与占用率计数器。

---

## 3. 不同后端的端到端表现

在模型权重完全一致的前提下，三组配置在五轮交错采样下的实测中位数如下（括号内为最小到最大值区间）：

| 配置                 | 582 Token TTFT (ms)            | 582 Token Decode (tok/s) | 2,202 Token TTFT (ms)             | 2,202 Token Decode (tok/s) |
| :------------------- | :----------------------------- | :----------------------- | :-------------------------------- | :------------------------- |
| **CPU（12 线程）**   | `3,190.06` (`3,063.9–3,246.3`) | `19.69` (`19.1–20.0`)    | `17,192.05` (`16,747.0–17,381.2`) | `12.85` (`12.4–13.4`)      |
| **CUDA `f16/f16`**   | `158.25` (`153.5–164.3`)       | `171.90` (`171.5–201.8`) | `1,048.19` (`1,039.1–1,049.2`)    | `142.40` (`141.8–155.5`)   |
| **CUDA `q8_0/q8_0`** | `175.90` (`169.5–182.1`)       | `160.84` (`160.7–189.0`) | `1,193.23` (`1,183.7–1,199.0`)    | `149.60` (`148.7–165.9`)   |

以 CUDA `f16/f16` 为基准，CUDA 后端在短、长输入下的 TTFT 分别比 CPU 快了 **20.2 倍** 与 **16.4 倍**，Decode 吞吐达到 CPU 的 **8.7 倍** 与 **11.1 倍**。切换 KV Cache 精度后则呈现出经典的算力与带宽权衡：开启 `q8_0/q8_0` 增加了量化与反量化开销，使短、长输入的 TTFT 分别上升约 **11.2%** 和 **13.8%**，短文本的 Decode 吞吐略降约 **6.4%**；但当输入拉长至 2,202 Token 时，`q8_0` 的 Decode 吞吐反超 `f16` 约 **5.1%**——随着上下文变长，读取 KV Cache 的显存带宽压力逐渐占据主导，量化后更小的访存体积开始兑现收益。

显存方面，无论是进程级读数还是纯 CUDA 分配峰值，开启 `q8_0/q8_0` 都带来了约 **708–720 MiB** 的稳定缩减：

| 测量口径                                  |      `f16/f16` |    `q8_0/q8_0` |                  显存节省 |
| :---------------------------------------- | -------------: | -------------: | ------------------------: |
| **服务进程显存（WDDM `DedicatedUsage`）** | `4,341.55 MiB` | `3,633.54 MiB` | `-708.01 MiB`（`-16.3%`） |
| **纯 CUDA 分配峰值（Nsight Trace）**      | `3,935.61 MiB` | `3,215.61 MiB` |             `-720.00 MiB` |

这里的 **720 MiB** 与底层内存布局严丝合缝：Phi-3 Mini 共 32 层、4096 个槽位，每槽存 K/V 两份 3072 维向量，每 32 个元素从 `f16` 的 64 字节压缩至 `q8_0` 的 34 字节（32 字节量化值加 2 字节缩放因子），理论节省量恰好为：

\[
32 \times 4096 \times 2 \times \frac{3072}{32} \times (64 - 34)\,\mathrm{B}
= 754\,974\,720\,\mathrm{B}
= 720\,\mathrm{MiB}.
\]

WDDM 口径比纯 CUDA 分配峰值高出约 400 MiB，主要包含驱动、上下文及显示栈等未计入 CUDA 分配事件的系统开销，因此两种口径的绝对数值不可混用对比。

---

## 4. 核函数执行的耗时拆解

在约 2.2K Token 输入、生成 16 个 Token 的 eager 模式下，两份独立 `f16/f16` 基线 Trace 的核函数执行中位数范围如下：

| Kernel 名称       | 执行阶段            | Launch 次数 | GPU 执行中位数 (µs) | Host API 中位数 (µs) |
| :---------------- | :------------------ | ----------: | :------------------ | :------------------- |
| `attn_chunk_96_1` | Prefill（16-query） |     `4,416` | `146.83–147.34`     | `3.25–3.61`          |
| `attn_chunk_96_1` | Decode（1-query）   |       `480` | `45.60–45.79`       | `2.91–4.76`          |
| `attn_combine_96` | Prefill（16-query） |     `4,416` | `4.96–4.99`         | `3.27–3.50`          |
| `attn_combine_96` | Decode（1-query）   |       `480` | `2.91–2.94`         | `2.88–4.68`          |

这组数字直观揭示了算子粒度的差异。主力计算核函数 `attn_chunk_96_1` 的单次 GPU 执行时长远大于主机侧 3–4 微秒的发射开销；但紧随其后负责结果归并的 `attn_combine_96` 非常轻，GPU 执行仅耗时 **3–5 微秒**，已经与 CPU 下发一次 `cuLaunchKernel` 处于同一量级。这也从侧面印证了线上保留 CUDA Graph（Torque）的必要性——若不将这类轻量算子打包成图，发射开销就会显著侵蚀端到端吞吐。

---

## 5. 线程块规模的调优验证

将 `attn_chunk_96_1` 从每块 4 Warp 缩小到 2 Warp、使总 Block 数翻倍后，两组对称交错采集的 Nsight Systems 核函数 GPU 中位数如下：

| `attn_chunk_96_1` 阶段（4 Warp → 2 Warp） | 第一组（先测 4W）               | 第二组（先测 2W）               |
| :---------------------------------------- | :------------------------------ | :------------------------------ |
| **Prefill（16-query）**                   | `147.34 → 149.41 µs`（`+1.4%`） | `146.83 → 149.02 µs`（`+1.5%`） |
| **Decode（1-query）**                     | `45.79 → 45.73 µs`              | `45.60 → 45.73 µs`              |

无论哪一版先跑，2 Warp 版本的 Prefill 均稳定变慢 **1.4%–1.5%**，Decode 基本持平。不挂 Profiler 的端到端服务复测结果同样没有给出切换理由：2,202 Token 输入下两组 TTFT 中位数互有微小胜负（`1,057.9 → 1,066.1 ms` 与 `1,059.0 → 1,056.4 ms`），短、长输入的 Decode 吞吐变化幅度均小于 **0.4%**。

拆小线程块未能带来提速，根源在于寄存器天花板。调用 `cuOccupancyMaxActiveBlocksPerMultiprocessor` 查询两版产物时，每 SM 最大驻留 Block 数确实从 **7 个翻倍到了 14 个**，但两版的单线程寄存器用量同为 **72 个**。换算成实际可驻留的 Warp 数，4 Warp 版的 \(7 \times 4\) 与 2 Warp 版的 \(14 \times 2\) 均为 **28 Warps/SM**（硬件上限为 48），理论占用率被同一道寄存器瓶颈锁死在 **58.3%**。缩小线程块只是把相同数量的 Warp 切成了更碎的 Block，既没有抬高并发上限，反而为 Prefill 增加了约 1.5% 的调度与分块开销。

---

## 6. 硬件瓶颈的计数器分析

为了从底层硬件验证上述结论，Nsight Compute 对上下文交界处紧挨着的两次启动——第 4,416 次（末次 16-query Prefill）与第 4,417 次（首次单 query Decode）——完成了定点采样。此时两者的 KV Cache 长度严格对齐在 ~2.2K 同一水位，得到的硬件指标如下：

| Block 规模 | Launch 类型 | DRAM 吞吐（峰值占比） | SM 吞吐（峰值占比） | 实测 Occupancy | 理论 Occupancy |
| :--------- | :---------- | --------------------: | ------------------: | -------------: | -------------: |
| **4 Warp** | Decode      |              `67.77%` |            `31.71%` |       `41.58%` |       `58.33%` |
| **2 Warp** | Decode      |              `67.76%` |            `30.97%` |       `42.15%` |       `58.33%` |
| **4 Warp** | Prefill     |              `17.62%` |            `81.77%` |       `55.69%` |       `58.33%` |
| **2 Warp** | Prefill     |              `17.37%` |            `81.75%` |       `56.14%` |       `58.33%` |

计数器清晰勾勒出两类负载截然相反的瓶颈形态：在同一 2.2K 上下文水位下，单 query Decode 是典型的 **Memory-bound**，DRAM 吞吐达到 **67.8%** 而 SM 利用率刚过三成；16-query Prefill 则反转为明显的 **Compute-bound**，SM 吞吐超过 **81%** 而显存带宽仅用去不到两成。至于 2 Warp 改动，其带来的实测 Achieved Occupancy 增幅仅在 **0.5 个百分点**左右，在带宽瓶颈、算力瓶颈与 72 寄存器上限均未松动的情况下，完全无法转化为端到端提速。

综合全部实测证据，本次调优的工程结论非常明确：保留原版 **4 Warp** 配置，线上维持 **CUDA Graph** 以消除轻量归并算子的发射开销；在显存受限或偏重长上下文生成的场景下，开启 **`q8_0` KV 量化**可以用约 11%–14% 的 TTFT 代价，换取 720 MiB 显存余量与约 5% 的长文 Decode 提速。后续若要进一步压榨 `attn_chunk_96_1` 的性能，突破口不在调整 CTA 规模，而在于压低单线程寄存器占用或继续优化 Decode 阶段的访存效率。
