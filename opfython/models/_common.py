# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Share the forest operations used by the public model implementations."""

import numpy as np
from numba import njit, prange

import opfython.math.distance as distance_module
import opfython.utils.constants as c

import opfython.utils.exception as e
from opfython.core.heap import Heap
from opfython.core.opf import OPF
from opfython.math.distance import log_squared_euclidean_distance

from opfython.subgraphs.knn import KNNSubgraph


@njit(cache=True, parallel=True, nogil=True)
def _predict_supervised_core(
    train_features, costs, predicted_labels, pre_computed, pre_distances, train_idx, query_idx, query_features
):
    """Predict every query in parallel over the complete-graph forest.

    Replicates the sequential prediction loop one operation at a time so the
    resulting floats and labels are identical, bit for bit.
    """

    m = query_features.shape[0]
    n = train_features.shape[0]

    conquerors = np.empty(m, dtype=np.int64)
    out_labels = np.empty(m, dtype=np.int64)

    for i in prange(m):
        j = 0

        k = 0
        conqueror = 0

        if pre_computed:
            weight = pre_distances[train_idx[0], query_idx[i]]
        else:
            weight = log_squared_euclidean_distance(train_features[0], query_features[i])

        min_cost = max(costs[0], weight)

        current_label = predicted_labels[0]

        while j < n - 1 and min_cost > costs[j + 1]:
            l = j + 1

            if pre_computed:
                weight = pre_distances[train_idx[l], query_idx[i]]
            else:
                weight = log_squared_euclidean_distance(train_features[l], query_features[i])

            temp_min_cost = max(costs[j + 1], weight)
            if temp_min_cost < min_cost:
                min_cost = temp_min_cost
                conqueror = l
                current_label = predicted_labels[l]

            j += 1

        conquerors[i] = conqueror
        out_labels[i] = current_label

    return conquerors, out_labels


@njit(cache=True, parallel=True, nogil=True)
def _relax_batch_core(features, idx, colors, p, cost_p, heap_cost_arr, pre_computed, pre_distances):
    """Compute the weights from `p` to every active node in parallel.

    The weights are bit-identical to calling the distance function one pair at
    a time; only their computation and the active-node selection are batched
    and parallelized.
    """

    n = features.shape[0]
    count = 0
    for q in range(n):
        if colors[q] != 2 and heap_cost_arr[q] > cost_p:
            count += 1

    active = np.empty(count, dtype=np.int64)
    j = 0
    for q in range(n):
        if colors[q] != 2 and heap_cost_arr[q] > cost_p:
            active[j] = q
            j += 1

    weights = np.empty(count, dtype=np.float64)
    current_costs = np.empty(count, dtype=np.float64)
    flags = np.empty(count, dtype=np.bool_)

    for j in prange(count):
        q = active[j]
        if pre_computed:
            weight = pre_distances[idx[p], idx[q]]
        else:
            weight = log_squared_euclidean_distance(features[p], features[q])

        weights[j] = weight
        current_costs[j] = max(cost_p, weight)
        flags[j] = current_costs[j] < heap_cost_arr[q]

    return active, weights, current_costs, flags


def _predict_knn(model: OPF, features: np.ndarray, indexes: np.ndarray | None) -> KNNSubgraph:
    subgraph = model.subgraph
    if not isinstance(subgraph, KNNSubgraph):
        raise e.BuildError("`subgraph` should be a KNNSubgraph before prediction.")

    predictions = KNNSubgraph(features, I=indexes)
    model._validate_pre_distances(predictions, subgraph)
    best_k = subgraph.best_k

    distances = np.zeros(best_k + 1)
    neighbours_idx = np.zeros(best_k + 1)

    for node in predictions.nodes:
        cost = -c.FLOAT_MAX
        distances.fill(c.FLOAT_MAX)

        for j, neighbour in enumerate(subgraph.nodes):
            if model.pre_computed_distance:
                distances[best_k] = model.pre_distances[node.idx][neighbour.idx]
            else:
                distances[best_k] = model.distance_fn(node.features, neighbour.features)

            neighbours_idx[best_k] = j
            cur_k = best_k

            # Strict comparisons preserve training-node order for equal distances
            while cur_k > 0 and distances[cur_k] < distances[cur_k - 1]:
                distances[cur_k], distances[cur_k - 1] = distances[cur_k - 1], distances[cur_k]
                neighbours_idx[cur_k], neighbours_idx[cur_k - 1] = neighbours_idx[cur_k - 1], neighbours_idx[cur_k]
                cur_k -= 1

        density = 0.0
        for k in range(best_k):
            density += np.exp(-distances[k] / subgraph.constant)
        density /= best_k
        density = (
            (c.MAX_DENSITY - 1)
            * (density - subgraph.min_density)
            / (subgraph.max_density - subgraph.min_density + c.EPSILON)
        ) + 1

        for k in range(best_k):
            if distances[k] != c.FLOAT_MAX:
                neighbour = subgraph.nodes[int(neighbours_idx[k])]
                current_cost = np.minimum(neighbour.cost, density)
                if current_cost > cost:
                    cost = current_cost
                    node.predicted_label = neighbour.predicted_label
                    node.cluster_label = neighbour.cluster_label

    return predictions


def _grow_minimax_forest(model: OPF, update_labels: bool = False) -> None:
    subgraph = model.subgraph
    if subgraph is None:
        raise e.BuildError("`subgraph` is None.")

    heap = Heap(size=subgraph.n_nodes)

    for i, node in enumerate(subgraph.nodes):
        if node.status == c.PROTOTYPE:
            node.pred = c.NIL
            node.predicted_label = node.label
            heap.cost[i] = 0
            heap.insert(i)
        else:
            heap.cost[i] = c.FLOAT_MAX

    nodes = subgraph.nodes
    heap_cost = heap.cost
    heap_update = heap.update
    distance_fn = model.distance_fn
    pre_distances = model.pre_distances
    pre_computed = model.pre_computed_distance

    # Compiled parallel path: weights for every active node are computed in
    # one batch without the GIL; the heap operations keep their exact order.
    fast_path = (
        not pre_computed
        and distance_fn is distance_module.DISTANCES["log_squared_euclidean"]
        and subgraph.n_nodes > 1
        and nodes[0].features.dtype == np.float64
    )

    if fast_path:
        features = np.asarray([n.features for n in nodes], dtype=np.float64)
        idx = np.asarray([n.idx for n in nodes], dtype=np.int64)
        dummy_pre = np.zeros((1, 1))
        heap_cost_arr = np.asarray(heap_cost, dtype=np.float64)

        while not heap.is_empty():
            p = heap.remove()
            nodes[p].cost = heap_cost[p]
            subgraph.idx_nodes.append(p)

            cost_p = heap_cost[p]
            active, weights, current_costs, flags = _relax_batch_core(
                features, idx, np.asarray(heap.color, dtype=np.int64), p, cost_p, heap_cost_arr, False, dummy_pre
            )

            node = nodes[p]
            for j in range(active.shape[0]):
                q = int(active[j])
                neighbour = nodes[q]

                if flags[j]:
                    neighbour.pred = p
                    neighbour.predicted_label = node.predicted_label
                    if update_labels:
                        neighbour.label = neighbour.predicted_label

                    heap_update(q, current_costs[j])
                    heap_cost_arr[q] = current_costs[j]
    else:
        while not heap.is_empty():
            p = heap.remove()
            node = nodes[p]
            subgraph.idx_nodes.append(p)
            node.cost = heap_cost[p]

            cost_p = heap_cost[p]
            for q, neighbour in enumerate(nodes):
                if p != q and cost_p < heap_cost[q]:
                    if pre_computed:
                        weight = pre_distances[node.idx][neighbour.idx]
                    else:
                        weight = distance_fn(node.features, neighbour.features)

                    current_cost = max(cost_p, weight)
                    if current_cost < heap_cost[q]:
                        neighbour.pred = p
                        neighbour.predicted_label = node.predicted_label
                        if update_labels:
                            neighbour.label = neighbour.predicted_label

                        heap_update(q, current_cost)
