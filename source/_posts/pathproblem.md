---
hidden: true
---

# An Ultimate Collection about Path Problems

开点超级大坑，把之前写过的一百个东西合并起来。东西非常多，所以善用目录跳转。

顾名思义，路径问题一般是让你找满足某个条件的最优路径，比如最短路，或者最短瓶颈路（比如MST），等等。

问题本身很简单，但我们有一万个不同的情形。让情况变得更复杂的是，这些情形通常可以 Direct Product 起来：

1. 无向图 vs 有向图
2. 非负权图 vs 负权图
3. 无权 vs 整数边权 vs 实数边权
4. s-t vs 单源 vs All-Pair
5. 正常模型 vs 并行算法 vs 动态插入

然后情形就变得复杂了起来。这里将会列举一些我读过/做过的东西。

## Minimum Spanning Trees and Bottleneck Paths

MST: 找到一个生成树，使得其边权和最小。

Bottleneck Path：找到一条路径，使得路径上的最大边权最小。

这两个问题存在着一些相似之处。

具体的东西可以看 {% post_link mst-and-bottleneck-path '这里' %}

## Single-Source Shortest Paths

### Non-negative, Undirected, Real Weights

还没读。

### Non-negative, Directed, Real Weights

还没读。

### Negative, Integer Weights - Weight Scaling and Low Diameter Decomposition

参考资料：{% post_link lowdiameterdecomp '这里' %}

### Negative, Real Weights - The Hard Case

#### Betweenness, Remote Sets, and Neutralizaion

完全一致的阅读体验：{% post_link ssspv2 '这里' %}

#### Betweenness and Shortcutting

在路上了。

### Planar Shortest Path

差不多的阅读体验：{% post_link planarsp '这里' %}

## Restricted Shortest Paths - Time to Approximate!

参考资料：{% post_link freqhop '这里' %}

## Problems in the Parallel World

### Parallel DFS

原版阅读体验：{% post_link paralleldfs '这里' %}

### Parallel Reachability - Introducing Shortcutting

差不多的阅读体验：{% post_link shortcut '这里' %}

这是最早 Shortcut 提出的地方，但因为我按照分类排序的，所以大家可能在上面已经看过什么是 Shortcutting 了()。

### Parallel Dijkstra - Growing Near Lists

初代阅读体验：{% post_link parallelsssp '这里' %}

## All-Pair Problems - Entering the Fine-Grained Realm

其实我不怎么会这个。

一些参考资料：{% post_link graph24 '这里' %}

## Dynamic Cases

这个更是不会。可能是因为 Dynamic Path 太难了。有一些资料可以参考 {% post_link aad24 '算设课程' %}。
